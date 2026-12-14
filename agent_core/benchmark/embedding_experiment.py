"""Experiment-only OpenAI-compatible embedding adapter with provider-attempt metering.
Native chunking, semantic index, cosine scoring and RRF are unchanged. No retries,
no fallback to lexical on provider failure, no persisted raw requests or vectors.
"""
from __future__ import annotations

import asyncio
import math
import time
from agent_core.benchmark.dataset_v2 import require, sha256
from agent_core.benchmark.experiment_v2 import BudgetDenied, request_guard


class MeteredEmbeddingProvider:
    def __init__(self, client, model, ledger, *, batch_size=20):
        require(bool(model) and 1 <= batch_size <= 64, 'invalid embedding provider settings')
        self.client, self.model, self.ledger, self.batch_size = client, model, ledger, batch_size
        self.dimension = None
        self.phase = 'index_build'

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        require(all(isinstance(t,str) and t.strip() for t in texts), 'empty embedding text')
        vectors=[]
        for start in range(0,len(texts),self.batch_size):
            batch=texts[start:start+self.batch_size]
            payload={'model':self.model,'input':batch}
            data=request_guard(payload,private_markers=('benchmark/dataset_v2/oracles/','benchmark/dataset_v2/reference/',
                'benchmark/dataset_v2/mutants/','__fe_agent_hidden__'))
            l=self.ledger
            try:
                l.before(len(data),sha256(data))
            except BudgetDenied as exc:
                raise BudgetDenied('embedding_'+str(exc)) from exc
            event=l.events[-1]
            event.update(phase=self.phase,input_texts=len(batch),input_utf8_bytes=sum(len(t.encode('utf-8')) for t in batch))
            started=time.monotonic(); tokens=None; actual_model=None
            try:
                async with asyncio.timeout(min(l.budget.provider_seconds,l.remaining_seconds())):
                    response=await self.client.embeddings.create(**payload)
                usage=getattr(response,'usage',None)
                tokens=getattr(usage,'total_tokens',None)
                actual_model=getattr(response,'model',None)
                items=sorted(response.data,key=lambda item:item.index)
                require([x.index for x in items]==list(range(len(batch))), 'embedding response index/count mismatch')
                for item in items:
                    vector=list(item.embedding)
                    require(bool(vector) and all(type(x) in (float,int) and math.isfinite(x) for x in vector) and any(x!=0 for x in vector), 'invalid embedding vector')
                    if self.dimension is None:self.dimension=len(vector)
                    require(len(vector)==self.dimension,'embedding dimension mismatch')
                    vectors.append(vector)
            except BaseException:
                event['provider_seconds']=round(time.monotonic()-started,6)
                l.after(status='failed',tokens=tokens,model=actual_model)
                raise
            event['provider_seconds']=round(time.monotonic()-started,6)
            l.after(status='succeeded',tokens=tokens,model=actual_model)
            u=l.usage(); c=l.usage(l.cell_id)
            if u['unknown_calls'] > l.budget.max_unknown_calls:raise BudgetDenied('embedding_unknown_usage_budget')
            if u['known_total_tokens'] > l.budget.max_tokens or c['known_total_tokens'] > l.budget.max_case_tokens:raise BudgetDenied('embedding_token_budget_overrun')
        return vectors


def embedding_usage(ledger,cell_id=None):
    events=[x for x in ledger.events if cell_id is None or x['cell_id']==cell_id]
    def metrics(e):
        return {'calls':len(e),'known_total_tokens':sum(x['tokens'] for x in e if x['tokens'] is not None),
            'unknown_calls':sum(x['tokens'] is None for x in e),'failed_calls':sum(x['status']!='succeeded' for x in e),
            'input_texts':sum(x.get('input_texts',0) for x in e),'input_utf8_bytes':sum(x.get('input_utf8_bytes',0) for x in e),
            'provider_seconds':round(sum(x.get('provider_seconds',0) for x in e),6)}
    return {**metrics(events),'phases':{p:metrics([x for x in events if x.get('phase')==p]) for p in ('index_build','query')}}


def assert_committed_index(index, tree):
    """Block ignored/untracked indexable content rather than transmitting it.
    tree is the regular Git blob inventory at the frozen revision; .git itself
    is not indexable. This is not a secret scanner for tracked source.
    """
    for f in index.files:
        if f.is_indexable:
            require(f.relative_path in tree and tree[f.relative_path][0] in ('100644','100755'), 'indexable file outside committed regular blobs')
