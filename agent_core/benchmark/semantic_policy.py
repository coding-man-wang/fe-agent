"""Experiment-only semantic corpus and result diversity policies.
No Oracle or task-specific path allowlist. Exact search is unaffected.
"""
from collections import Counter
from pathlib import PurePosixPath
from agent_core.benchmark.dataset_v2 import require

LOCKFILES = frozenset({'package-lock.json','npm-shrinkwrap.json','yarn.lock','pnpm-lock.yaml','bun.lock','bun.lockb','poetry.lock','uv.lock','pipfile.lock','cargo.lock','gemfile.lock','composer.lock','packages.lock.json','pubspec.lock','gradle.lockfile','go.sum'})


def is_lockfile(path):
    return PurePosixPath(path).name.casefold() in LOCKFILES


def filter_corpus(chunks, policy):
    require(policy in ('all','exclude_lockfiles'), 'unknown semantic corpus policy')
    included = [c for c in chunks if policy == 'all' or not is_lockfile(c.relative_path)]
    excluded = Counter(c.relative_path for c in chunks if policy != 'all' and is_lockfile(c.relative_path))
    require(bool(included), 'semantic corpus empty after filtering')
    return included, {'policy':policy,'input_chunks':len(chunks),'included_chunks':len(included),
                      'excluded_chunks':sum(excluded.values()),'excluded_paths':dict(sorted(excluded.items()))}


def select_semantic_results(ranked, *, top_k, policy):
    """Input is native cosine-ranked results. Stable first chunk per file =
    maximum chunk score. This is a different output unit, not equal chunk budget.
    """
    require(top_k >= 1 and policy in ('chunk_top_k','file_top_k'), 'invalid semantic diversity policy')
    if policy == 'chunk_top_k':
        return list(ranked[:top_k])
    seen=set(); selected=[]
    for item in ranked:
        path=item.chunk.relative_path
        if path in seen: continue
        seen.add(path); selected.append(item)
        if len(selected)==top_k: break
    return selected


def noise_metrics(queries):
    # Earlier evidence may carry only file paths. Do not invent chunk counts.
    if any(q.get('semantic_paths') and 'semantic_chunks' not in q for q in queries):
        return {}
    chunks=unique=lock=lock_files=0
    for q in queries:
        entries=q.get('semantic_chunks',[])
        paths={x['path'] for x in entries}
        require(paths==set(q.get('semantic_paths',[])), 'semantic noise trace mismatch')
        chunks+=len(entries); unique+=len(paths)
        lock+=sum(is_lockfile(x['path']) for x in entries)
        lock_files+=sum(is_lockfile(p) for p in paths)
    return {'semantic_chunk_hits':chunks,'semantic_file_hits':unique,
            'semantic_duplicate_chunk_hits':chunks-unique,'semantic_lockfile_chunk_hits':lock,
            'semantic_lockfile_file_hits':lock_files}
