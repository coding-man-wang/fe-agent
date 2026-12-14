"""Opt-in experiment cache. Trusted local storage, not a signed remote artifact.
The current native chunker is always run; only its ordered embedding inputs
are cached. Queries remain freshly embedded per cell.
"""
from __future__ import annotations
import math
from pathlib import Path
from agent_core.benchmark.dataset_v2 import require, strict_json
from agent_core.benchmark.experiment_v2 import digest, atomic_json

MAX_SNAPSHOT_BYTES = 128 * 1024 * 1024


def index_identity(*, revision, repository_name, config, chunks, texts):
    require(len(chunks) == len(texts) > 0 and len({c.chunk_id for c in chunks})==len(chunks), 'empty, duplicate or mismatched index inputs')
    return {'schema': 1, 'revision': revision, 'repository_name': repository_name,
            'model': config.model, 'endpoint_sha256': config.endpoint_sha256,
            'namespace': config.cache_namespace, 'chunk_lines': config.chunk_lines,
            'overlap_lines': config.overlap_lines, 'batch_size': config.batch_size,
            'inputs': [{'chunk_id': c.chunk_id, 'text_sha256': digest(t)} for c,t in zip(chunks,texts)]}


def validate_vectors(vectors, count):
    require(isinstance(vectors,list) and len(vectors)==count and count>0, 'snapshot vector count mismatch')
    dim=None
    for v in vectors:
        require(isinstance(v,list) and 0<len(v)<=65536 and all(type(x) in (int,float) and math.isfinite(x) for x in v) and any(x!=0 for x in v), 'invalid snapshot vector')
        if dim is None: dim=len(v)
        require(len(v)==dim, 'snapshot dimension mismatch')
    return dim


def _read(path, identity):
    require(not path.is_symlink() and path.is_file() and path.stat().st_size<=MAX_SNAPSHOT_BYTES, 'invalid snapshot file')
    envelope=strict_json(path.read_bytes())
    require(set(envelope)=={'payload','sha256'}, 'snapshot envelope mismatch')
    p=envelope['payload']
    require(digest(p)==envelope['sha256'] and p['identity']==identity, 'snapshot integrity/identity mismatch')
    require(set(p)=={'identity','vectors','dimension','build_usage'}, 'snapshot payload mismatch')
    require(validate_vectors(p['vectors'],len(identity['inputs']))==p['dimension'], 'snapshot dimension metadata mismatch')
    u=p['build_usage']
    require(set(u)=={'calls','known_total_tokens'} and all(type(x) is int and x>=0 for x in u.values()) and u['calls']>0, 'snapshot build usage invalid')
    return p,envelope['sha256']


async def load_or_build(root: Path, identity: dict, provider, texts: list[str]):
    """Exclusive per-key lock; contention or stale lock fails closed, no hidden
    rebuilding on corruption. Atomic JSON publish after a complete valid build.
    No credential or raw embedding text written to this cache.
    """
    require(provider.phase=='index_build' and provider.model==identity['model'], 'cache provider/phase mismatch')
    require([digest(t) for t in texts]==[i['text_sha256'] for i in identity['inputs']], 'cache text identity mismatch')
    root.mkdir(parents=True,exist_ok=True,mode=0o700)
    require(not root.is_symlink(), 'linked cache directory')
    key=digest(identity); path=root/(key+'.json'); lock=root/(key+'.lock')
    lock.mkdir()  # competing process must retry explicitly, never silently rebuild
    try:
        if path.exists() or path.is_symlink():
            p,checksum=_read(path,identity)
            status='hit'
        else:
            before=provider.ledger.usage(provider.ledger.cell_id)
            vectors=await provider.embed(texts)
            after=provider.ledger.usage(provider.ledger.cell_id)
            require(after['unknown_calls']==before['unknown_calls'] and after['failed_calls']==before['failed_calls'], 'invalid build usage')
            p={'identity':identity,'vectors':vectors,'dimension':validate_vectors(vectors,len(texts)),
               'build_usage':{k:after[k]-before[k] for k in ('calls','known_total_tokens')}}
            require(p['build_usage']['calls']>0,'unmetered cache build')
            checksum=digest(p)
            from agent_core.benchmark.experiment_v2 import canonical
            envelope={'payload':p,'sha256':checksum}
            require(len(canonical(envelope))+1<=MAX_SNAPSHOT_BYTES,'snapshot too large')
            atomic_json(path,envelope)
            status='built'
        provider.dimension=p['dimension']
        return p['vectors'], {'status':status,'key':key,'snapshot_sha256':checksum,'dimension':p['dimension'],
                'chunks':len(texts),'original_build_usage':p['build_usage']}
    finally:
        lock.rmdir()
