"""Install v1.6.1 over the exact v1.6 delivery; strict preflight, no blind overwrite."""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tempfile


def normalize(raw: bytes) -> bytes:
    return raw.decode('utf-8').replace('\r\n', '\n').encode('utf-8')


def sha(raw: bytes) -> str:
    return hashlib.sha256(normalize(raw)).hexdigest()


def checked(root: Path, relative: str) -> Path:
    logical = PurePosixPath(relative)
    if logical.is_absolute() or '..' in logical.parts or '\\' in relative or ':' in relative:
        raise ValueError(f'unsafe manifest path: {relative}')
    path = root.joinpath(*logical.parts)
    if any(p.is_symlink() for p in [path, *path.parents] if p != root and p.is_relative_to(root)):
        raise ValueError(f'symlink target refused: {relative}')
    if not path.resolve().is_relative_to(root):
        raise ValueError(f'target escapes repository: {relative}')
    return path


def plan_changes(root: Path, package: Path):
    if not (root/'pyproject.toml').is_file() or not (root/'agent_core/agentic_retrieval/catalog.py').is_file():
        raise ValueError('target must be an existing FE-Agent checkout with v1.6 installed')
    manifest = json.loads((package/'manifest.json').read_text(encoding='utf-8'))
    plan = []
    for relative, entry in manifest.items():
        path = checked(root, relative)
        source = checked(package, relative).read_bytes()
        if sha(source) != entry['after']:
            raise ValueError(f'delivery integrity mismatch: {relative}')
        ast.parse(normalize(source), filename=relative)
        original = path.read_bytes() if path.exists() else None
        current_sha = sha(original) if original is not None else None
        if current_sha == entry['after']:
            continue
        if current_sha != entry['before']:
            raise ValueError(f'baseline conflict: {relative}; expected {entry["before"]}, actual {current_sha}; no files written')
        content = normalize(source)
        if original is not None and b'\r\n' in original and b'\n' not in original.replace(b'\r\n', b''):
            content = content.replace(b'\n', b'\r\n')
        plan.append((path, original, content))
    return plan


def replace(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.v161-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data)
        if path.exists():
            os.chmod(temporary, path.stat().st_mode)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def current(root, path):
    checked(root, path.relative_to(root).as_posix())
    return path.read_bytes() if path.exists() else None


def apply(root, plan):
    for path, original, _ in plan:
        if current(root, path) != original:
            raise RuntimeError(f'concurrent edit: {path}')
    done = []
    try:
        for path, original, content in plan:
            if current(root, path) != original:
                raise RuntimeError(f'concurrent edit: {path}')
            replace(path, content)
            done.append((path, original, content))
    except BaseException:
        conflicts = []
        for path, original, content in reversed(done):
            if current(root, path) != content:
                conflicts.append(str(path))
                continue
            if original is None:
                path.unlink()
            else:
                replace(path, original)
        if conflicts:
            raise RuntimeError('rollback conflict; review feature branch: ' + ', '.join(conflicts))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo', type=Path)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    root = args.repo.resolve(strict=True)
    package = Path(__file__).resolve().parent
    if root == package:
        parser.error('target must be your existing FE-Agent repository')
    try:
        plan = plan_changes(root, package)
        for path, original, _ in plan:
            print(('ADD' if original is None else 'UPDATE'), path.relative_to(root).as_posix())
        if args.check:
            print(f'Preflight OK: {len(plan)} changes; no files written')
        else:
            apply(root, plan)
            print(f'Installed: {len(plan)} changes; review git diff and run tests')
    except Exception as exc:
        parser.exit(2, f'Installation refused: {exc}\n')


if __name__ == '__main__':
    main()
