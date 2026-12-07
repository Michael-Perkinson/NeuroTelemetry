"""Per-photometry-file timing/settings cache.

The same animal can be recorded on several days, so a single global
"last used" injection value is unsafe. Settings are keyed by the photometry
file path, with an unambiguous filename fallback when a file is moved.
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import IO, Any

from PySide6.QtCore import QStandardPaths

CACHE_VERSION = 2
DATETIME_FORMAT = "%d/%m/%Y %I:%M:%S %p"
DATETIME_PATTERN = re.compile(r"^\d{2}/\d{2}/\d{4} \d{2}:\d{2}:\d{2} (?:AM|PM)$")
REQUIRED_KEYS = (
    "photometry_start_time",
    "injection_sec",
    "pre_min",
    "post_min",
    "bin_min",
    "gap_min",
    "generate_report",
)
# Match the GUI widget ranges so a cache record can always be applied exactly.
INJECTION_MAX = 99_999
PRE_MAX = 1_000
POST_MAX = 10_000
BIN_MAX = 1_000
GAP_MAX = 30.0


def _cache_path() -> Path:
    base = QStandardPaths.writableLocation(
        QStandardPaths.StandardLocation.AppConfigLocation
    )
    root = Path(base) if base else Path.home() / ".config"
    return root / "NeuroTelemetry" / "photometry_file_settings.json"


def _path_key(path: Path) -> str:
    try:
        return str(path.resolve()).casefold()
    except OSError:
        return str(path.absolute()).casefold()


def _name_key(path: Path) -> str:
    return path.name.casefold()


def _empty_cache() -> dict[str, Any]:
    return {"version": CACHE_VERSION, "by_path": {}, "by_name": {}}


def _valid_entry(entry: object) -> bool:
    if not isinstance(entry, dict) or any(key not in entry for key in REQUIRED_KEYS):
        return False
    when = entry["photometry_start_time"]
    if not isinstance(when, str) or DATETIME_PATTERN.fullmatch(when) is None:
        return False
    try:
        parsed = datetime.strptime(when, DATETIME_FORMAT)
    except ValueError:
        return False
    if parsed.strftime(DATETIME_FORMAT) != when:
        return False
    for key, maximum in (
        ("injection_sec", INJECTION_MAX),
        ("pre_min", PRE_MAX),
        ("post_min", POST_MAX),
        ("bin_min", BIN_MAX),
    ):
        value = entry[key]
        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or not 0 <= value <= maximum
        ):
            return False
    if entry["pre_min"] < 1 or entry["post_min"] < 1 or entry["bin_min"] < 1:
        return False
    gap = entry["gap_min"]
    if isinstance(gap, bool) or not isinstance(gap, (int, float)):
        return False
    if isinstance(gap, int):
        if not 0 <= gap <= GAP_MAX:
            return False
    elif not math.isfinite(gap) or not 0 <= gap <= GAP_MAX:
        return False
    return isinstance(entry["generate_report"], bool)


def _valid_name_record(record: object) -> bool:
    return (
        isinstance(record, dict)
        and isinstance(record.get("path"), str)
        and _valid_entry(record.get("entry"))
    )


def _read_cache() -> dict[str, Any]:
    path = _cache_path()
    if not path.is_file():
        return _empty_cache()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return _empty_cache()
    if (
        not isinstance(data, dict)
        or data.get("version") != CACHE_VERSION
        or not isinstance(data.get("by_path"), dict)
        or not isinstance(data.get("by_name"), dict)
    ):
        return _empty_cache()
    return data


def _write_cache(data: dict[str, Any]) -> None:
    destination = _cache_path()
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=destination.parent,
        prefix=".photometry_file_settings_",
        suffix=".tmp",
        delete=False,
    )
    temporary = Path(handle.name)
    try:
        with handle:
            json.dump(data, handle, indent=2, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


class _CacheLock:
    """OS-backed cross-process lock; holder death releases it automatically."""

    def __init__(self, timeout: float = 5.0) -> None:
        self.timeout = timeout
        self.path = _cache_path().with_suffix(".lock")
        self.handle: IO[bytes] | None = None

    def __enter__(self) -> _CacheLock:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("a+b")
        self.handle.seek(0, os.SEEK_END)
        if self.handle.tell() == 0:
            self.handle.write(b"\0")
            self.handle.flush()
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                _lock_file(self.handle)
                return self
            except OSError:
                if time.monotonic() >= deadline:
                    self.handle.close()
                    self.handle = None
                    raise TimeoutError(
                        "Timed out waiting for photometry settings lock"
                    ) from None
                time.sleep(0.05)

    def __exit__(self, *args: object) -> None:
        if self.handle is not None:
            _unlock_file(self.handle)
            self.handle.close()
            self.handle = None


if os.name == "nt":
    import msvcrt

    def _lock_file(handle) -> None:
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)  # type: ignore[attr-defined]

    def _unlock_file(handle) -> None:
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)  # type: ignore[attr-defined]

else:
    import fcntl

    def _lock_file(handle) -> None:
        fcntl.flock(  # type: ignore[attr-defined]
            handle.fileno(),
            fcntl.LOCK_EX | fcntl.LOCK_NB,  # type: ignore[attr-defined]
        )

    def _unlock_file(handle) -> None:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)  # type: ignore[attr-defined]


def load_photometry_file_settings(path: Path) -> dict[str, Any] | None:
    """Return unambiguous saved settings for this photometry file, or None."""
    data = _read_cache()
    exact = data["by_path"].get(_path_key(path))
    if _valid_entry(exact):
        return exact
    candidates = data["by_name"].get(_name_key(path), [])
    if not isinstance(candidates, list):
        return None
    valid = [
        record["entry"]
        for record in candidates
        if _valid_name_record(record) and record["path"] != _path_key(path)
    ]
    return valid[0] if len(valid) == 1 else None


def save_photometry_file_settings(path: Path, values: dict[str, Any]) -> None:
    """Persist settings for this exact photometry file and its filename."""
    if not _valid_entry(values):
        raise ValueError("Refusing to save an invalid photometry settings record")
    path_key = _path_key(path)
    name_key = _name_key(path)
    with _CacheLock():
        data = _read_cache()
        data["by_path"][path_key] = values
        candidates = [
            record
            for record in data["by_name"].get(name_key, [])
            if isinstance(record, dict) and record.get("path") != path_key
        ]
        candidates.append({"path": path_key, "entry": values})
        data["by_name"][name_key] = candidates
        _write_cache(data)


def clear_photometry_file_settings(path: Path) -> None:
    """Forget saved settings for this photometry file."""
    path_key = _path_key(path)
    name_key = _name_key(path)
    with _CacheLock():
        data = _read_cache()
        data["by_path"].pop(path_key, None)
        remaining = [
            record
            for record in data["by_name"].get(name_key, [])
            if isinstance(record, dict) and record.get("path") != path_key
        ]
        if remaining:
            data["by_name"][name_key] = remaining
        else:
            data["by_name"].pop(name_key, None)
        _write_cache(data)
