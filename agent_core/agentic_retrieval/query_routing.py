"""Bounded, catalog-only normalization for model-generated path queries."""
from pathlib import PurePosixPath
import re

_SUFFIXES = {'.ts', '.tsx', '.js', '.jsx', '.vue', '.mjs', '.cjs', '.json', '.py', '.md', '.yaml', '.yml', '.toml', '.css', '.html', '.txt'}


def path_query_shape(query, paths, *, is_safe):
    """Return (kind, matches). Explicit missing paths never become fuzzy searches."""
    tokens = re.findall(r'[^\s,;()\[\]`\'\"]+', query)
    if any('\\' in t or t.startswith('/') or re.match(r'^[A-Za-z]:', t)
           or '..' in t.split('/') for t in tokens):
        return 'unsafe', []
    explicit = [t for t in tokens if '/' in t or PurePosixPath(t).suffix.lower() in _SUFFIXES]
    if explicit:
        if any(not is_safe(t) for t in explicit):
            return 'unsafe', []
        hits = set()
        for token in explicit:
            if '/' in token:
                hits.update(p for p in paths if p == token)
            else:
                hits.update(p for p in paths if PurePosixPath(p).name == token)
        return 'explicit', sorted(hits)
    return 'implicit', []


def stem_matches(tokens, paths):
    names = set(tokens)
    return sorted(p for p in paths if PurePosixPath(p).stem in names)
