"""Small, strict configuration helpers for vehicular inputs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def load_config(path: str | Path) -> tuple[dict, Path]:
    source = Path(path).expanduser().resolve()
    config = json.loads(source.read_text())
    if config.get("schema_version") != 1:
        raise ValueError("Expected vehicular config schema_version=1")
    if not isinstance(config.get("fixture"), dict):
        raise ValueError("Missing fixture configuration")
    return config, source


def input_path(config_file: Path, value: str) -> Path:
    return (config_file.parent / value).resolve()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
