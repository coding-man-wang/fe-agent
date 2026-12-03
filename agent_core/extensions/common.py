from __future__ import annotations
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any


class ExtensionError(ValueError):
    """Safe error code; do not expose remote exception contents to the model."""


def encode(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def decode(data: bytes):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ExtensionError('duplicate_json_key')
            result[key] = value
        return result
    def invalid(_):
        raise ExtensionError('invalid_json_number')
    return json.loads(data.decode('utf-8'), object_pairs_hook=pairs, parse_constant=invalid)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def identifier(value: str) -> str:
    if not re.fullmatch(r'[a-z][a-z0-9_-]{0,47}', value):
        raise ExtensionError('invalid_identifier')
    return value


def safe_file(root: Path, relative: str) -> Path:
    parts = relative.split('/')
    if not relative or any(p in ('', '.', '..') or ':' in p or '\\' in p or '\0' in p for p in parts):
        raise ExtensionError('invalid_relative_path')
    root = root.resolve(strict=True)
    path = root
    for part in parts:
        path = path / part
        if path.is_symlink() or getattr(path, 'is_junction', lambda: False)():
            raise ExtensionError('linked_path_denied')
    path = path.resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ExtensionError('path_denied')
    return path


def read_limited(path: Path, limit: int) -> bytes:
    with path.open('rb') as file:
        data = file.read(limit + 1)
    if len(data) > limit:
        raise ExtensionError('file_too_large')
    return data


class Audit:
    """Metadata only, no arguments, credentials, prompts or remote output."""
    def __init__(self):
        self.events: list[dict] = []

    def record(self, event: str, **metadata):
        self.events.append({'seq': len(self.events)+1, 'event': event, **metadata})

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive output: never overwrite an earlier run.
        with path.open('xb') as file:
            for event in self.events:
                file.write(encode(event)+b'\n')
            file.flush()
            os.fsync(file.fileno())
