from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def isolate_application_logs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Keep lazy application logs inside each test's temporary directory."""
    import src.core.logger as logger

    for handler in logger._LOGGER.handlers[:]:
        handler.close()
        logger._LOGGER.removeHandler(handler)
    monkeypatch.setattr(logger, "LOG_DIR", tmp_path / "logs")
    yield
    for handler in logger._LOGGER.handlers[:]:
        handler.close()
        logger._LOGGER.removeHandler(handler)


@pytest.fixture
def local_tmpdir(tmp_path: Path) -> Path:
    """Provide an isolated temporary directory without touching the repo."""
    return tmp_path
