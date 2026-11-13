"""Shared persistence helpers for analysis run manifests."""

import json
from pathlib import Path


def write_run_config(config_path: Path, metadata: dict) -> None:
    """Write a run manifest using the common JSON formatting and encoding."""
    config_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
