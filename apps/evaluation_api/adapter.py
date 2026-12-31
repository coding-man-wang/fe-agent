"""The only boundary aware of native dataset internals."""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import stat
from .config import Settings
from .errors import AppError


@dataclass(frozen=True)
class CaseSnapshot:
    case_id: str
    split: str
    requirement: str
    repository_name: str
    base_commit_sha: str
    input_digest: str


@dataclass(frozen=True)
class DatasetSnapshot:
    dataset_key: str
    native_dataset_id: str
    manifest_sha256: str
    repository_name: str
    base_commit_sha: str
    source_key: str
    cases: tuple[CaseSnapshot, ...]


def _linked(p: Path) -> bool:
    return p.is_symlink() or getattr(p, "is_junction", lambda: False)()


def _preflight(root: Path, settings: Settings):
    if not root.is_dir():
        raise AppError(
            404, "source_not_found", "Configured dataset directory does not exist"
        )
    if _linked(root):
        raise AppError(409, "dataset_rejected", "Linked dataset root is not supported")
    count = total = 0

    def fail_walk(error):
        raise error

    for base, dirs, files in os.walk(root, followlinks=False, onerror=fail_walk):
        for name in dirs + files:
            p = Path(base) / name

            count += 1
            if _linked(p):
                raise AppError(
                    409, "dataset_rejected", "Linked dataset entries are not supported"
                )
            mode = p.lstat().st_mode
            if not (stat.S_ISDIR(mode) if name in dirs else stat.S_ISREG(mode)):
                raise AppError(409, "dataset_rejected", "Unsupported dataset entry")
            if name in files:
                total += p.stat().st_size
            if count > settings.max_dataset_files or total > settings.max_dataset_bytes:
                raise AppError(
                    409, "dataset_limits", "Dataset exceeds configured import limits"
                )


def load_snapshot(
    settings: Settings, source_key: str, expected_digest: str | None
) -> DatasetSnapshot:
    if source_key != settings.dataset_source_key:
        raise AppError(404, "source_not_found", "Unknown dataset source")
    if expected_digest is not None and not re.fullmatch(
        r"[0-9a-f]{64}", expected_digest
    ):
        raise AppError(
            422, "invalid_digest", "Expected digest must be lowercase SHA-256"
        )
    try:
        from agent_core.benchmark.dataset_v2 import Dataset, DatasetError
    except ImportError as exc:
        raise AppError(
            503,
            "native_loader_missing",
            "Install FE-Agent v2 dataset module before import",
        ) from exc
    try:
        _preflight(settings.dataset_dir, settings)
        native = Dataset(settings.dataset_dir, expected_manifest_sha256=expected_digest)
        m = native.manifest
        snapshots = []
        for cid, case in native.cases.items():
            data = case.input.agent_input()
            allowed = {
                key: data[key]
                for key in (
                    "case_id",
                    "requirement",
                    "repository_name",
                    "base_commit_sha",
                )
            }
            if (
                allowed["case_id"] != cid
                or allowed["repository_name"] != m.repository_name
                or allowed["base_commit_sha"] != m.repository_revision
            ):
                raise ValueError("identity mismatch")
            if not all(isinstance(v, str) for v in allowed.values()):
                raise ValueError("invalid input")
            raw = json.dumps(
                allowed, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
            snapshots.append(
                CaseSnapshot(
                    cid,
                    case.row.split,
                    allowed["requirement"],
                    allowed["repository_name"],
                    allowed["base_commit_sha"],
                    hashlib.sha256(raw).hexdigest(),
                )
            )
        if not snapshots:
            raise ValueError("empty dataset")
        return DatasetSnapshot(
            m.dataset_id,
            m.dataset_id,
            native.manifest_sha256,
            m.repository_name,
            m.repository_revision,
            source_key,
            tuple(sorted(snapshots, key=lambda c: c.case_id)),
        )
    except AppError:
        raise
    except (
        DatasetError,
        OSError,
        ValueError,
        KeyError,
        AttributeError,
        TypeError,
    ) as exc:
        # Never return native validation errors: may contain paths or oracle fields.
        raise AppError(
            409,
            "dataset_rejected",
            "Dataset contract, identity, digest or artifact validation failed",
        ) from exc
