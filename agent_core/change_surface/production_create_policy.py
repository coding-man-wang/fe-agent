"""Opt-in authorization of prospective source files, independent of the model and oracle.

The policy is supplied by the operator, not discovered from repository instructions.
A policy authorizes exact paths, not the entire parent directory.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path, PurePosixPath

from agent_core.change_surface.create_target_policy import CreateTargetPolicyError

ENV_NAME = "FE_AGENT_PRODUCTION_CREATE_POLICY"
_SUFFIXES = {".vue", ".ts", ".tsx", ".js", ".jsx"}
_RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}


def _fail(message: str):
    raise CreateTargetPolicyError(message)


def _git(root: Path, *args: str) -> str:
    try:
        return subprocess.run(["git", "-C", str(root), *args], check=True,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              timeout=15).stdout.decode("utf-8").strip()
    except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
        raise CreateTargetPolicyError("production create: git identity check failed") from exc


def git_common_dir(root: Path) -> Path:
    return Path(_git(root, "rev-parse", "--path-format=absolute", "--git-common-dir")).resolve(strict=True)


def canonical_source_path(raw: str) -> str:
    if not isinstance(raw, str) or not raw or len(raw) > 512 or any(ord(c) < 32 or ord(c) == 127 for c in raw):
        _fail("invalid production create path")
    if any(c in raw for c in '\\:*?"<>|'):
        _fail("invalid production create path characters")
    parts = raw.split("/")
    if len(parts) < 3 or parts[0] != "src":
        _fail("production create must be under an existing src subdirectory")
    if any(not p or p in {".", ".."} or p.startswith(".") or p.endswith((".", " "))
           or p.casefold() in {"node_modules", "tests", "test", "__tests__", "dist", "build"}
           or p.split(".")[0].casefold() in _RESERVED for p in parts):
        _fail("unsafe production create path segment")
    path = PurePosixPath(raw)
    if path.is_absolute() or path.as_posix() != raw or path.suffix not in _SUFFIXES:
        _fail("unsupported production source filename")
    if raw.casefold().endswith((".test.ts", ".spec.ts", ".test.js", ".spec.js", ".test.tsx", ".spec.tsx", ".test.jsx", ".spec.jsx", ".d.ts", ".config.ts", ".config.js")):
        _fail("test, declaration and config files are not production create targets")
    return raw


def _is_link(path: Path) -> bool:
    return path.is_symlink() or bool(getattr(path, "is_junction", lambda: False)())


def _target_absent(root: Path, path: str) -> bool:
    """Check all ancestors and case-fold aliases; do not create directories."""
    parent = root
    parts = path.split("/")
    for part in parts[:-1]:
        try:
            matches = [p for p in parent.iterdir() if p.name.casefold() == part.casefold()]
        except OSError as exc:
            raise CreateTargetPolicyError("cannot inspect create parent") from exc
        if len(matches) != 1 or matches[0].name != part:
            _fail("create parent missing or has case alias")
        parent = matches[0]
        if _is_link(parent) or not parent.is_dir() or not parent.resolve(strict=True).is_relative_to(root):
            _fail("unsafe create parent")
    try:
        matches = [p for p in parent.iterdir() if p.name.casefold() == parts[-1].casefold()]
    except OSError as exc:
        raise CreateTargetPolicyError("cannot inspect create target") from exc
    if matches:
        # An exact regular existing file may be consumed by a later task, but is no longer creatable.
        if len(matches) != 1 or matches[0].name != parts[-1] or _is_link(matches[0]) or not matches[0].is_file():
            _fail("create target conflicts with a path alias, link or directory")
        return False
    return True


def _no_duplicates(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            _fail("duplicate production create policy key")
        result[k] = v
    return result


class ProductionCreatePolicy:
    """Fail closed unless a trusted external policy explicitly permits the exact file."""

    @classmethod
    def discover(cls, repository_root: str | Path) -> list[str]:
        config = os.environ.get(ENV_NAME)
        if not config:
            return []
        try:
            root = Path(repository_root).resolve(strict=True)
            path = Path(config)
            if not path.is_absolute() or not path.is_file() or path.is_symlink():
                _fail("production create policy must be an absolute regular file")
            common = git_common_dir(root)
            if path.resolve().is_relative_to(root) or path.resolve().is_relative_to(common):
                _fail("production create policy must be outside the target worktree and git metadata")
            if path.stat().st_size > 64_000:
                _fail("production create policy too large")
            data = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_no_duplicates)
            if not isinstance(data, dict) or set(data) != {"schema_version", "repository_git_dir", "base_revision", "allowed_paths"} or type(data["schema_version"]) is not int or data["schema_version"] != 1:
                _fail("invalid production create policy schema")
            if not isinstance(data["repository_git_dir"], str) or not Path(data["repository_git_dir"]).is_absolute() or Path(data["repository_git_dir"]).resolve(strict=True) != common:
                _fail("production create policy repository identity mismatch")
            revision = data["base_revision"]
            if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
                _fail("invalid base revision")
            # Full Execution uses linked worktrees and may advance HEAD after a successful task.
            _git(root, "merge-base", "--is-ancestor", revision, "HEAD")
            paths = data["allowed_paths"]
            if not isinstance(paths, list) or not 1 <= len(paths) <= 32:
                _fail("invalid production create allowlist")
            paths = [canonical_source_path(p) for p in paths]
            if len({p.casefold() for p in paths}) != len(paths):
                _fail("duplicate or case-aliased production create paths")
            return sorted(p for p in paths if _target_absent(root, p))
        except CreateTargetPolicyError:
            raise
        except (OSError, ValueError, TypeError, subprocess.SubprocessError) as exc:
            raise CreateTargetPolicyError("invalid production create policy") from exc

    @classmethod
    def validate(cls, *, repository_root: str | Path, relative_path: str) -> str:
        canonical_source_path(relative_path)
        if relative_path not in cls.discover(repository_root):
            _fail(f"production create is not authorized or target now exists: {relative_path}")
        return relative_path
