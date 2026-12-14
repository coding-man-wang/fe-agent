"""Capture actual native ranking and replay selection with no search/provider.
Snapshots contain source-derived evidence. Keep outside Web and frozen dataset.
"""
from __future__ import annotations
from agent_core.benchmark.dataset_v2 import require
from agent_core.benchmark.experiment_v2 import digest


def selection_decisions(ranked, selection, *, max_files, max_total_bytes):
    """Derive explicit reasons from the actual ranking and native budget loop.
    Require parity with native output; fail rather than silently approximate.
    """
    used=0; selected=[]; skipped=[]; decisions=[]
    for rank,f in enumerate(ranked,1):
        before=used
        if len(selected)>=max_files: reason='max_files_exceeded';skipped.append(f.relative_path)
        elif used+f.size_bytes>max_total_bytes: reason='max_bytes_exceeded';skipped.append(f.relative_path)
        else: reason='selected';selected.append(f.relative_path);used+=f.size_bytes
        decisions.append({'rank':rank,'path':f.relative_path,'size_bytes':f.size_bytes,'bytes_before':before,'bytes_after':used,'reason':reason})
    require(selected==[f.relative_path for f in selection.selected_files] and skipped==list(selection.skipped_by_budget) and used==selection.total_selected_bytes,'native decision trace mismatch')
    return decisions


def snapshot_selection(*, index, hybrid_responses, task, query_specs, selector, ranked, selection, max_files, max_total_bytes):
    config={k:getattr(selector,k) for k in ('query_rrf_k','selection_rrf_k','retrieval_weight','policy_weight')}
    p={'schema':1,'index':index.model_dump(mode='json'),'hybrid_responses':[x.model_dump(mode='json') for x in hybrid_responses],
       'task':task.model_dump(mode='json'),'query_specs':[x.model_dump(mode='json') for x in (query_specs or [])],
       'selector_config':config,'max_files':max_files,'max_total_bytes':max_total_bytes,
       'ranked':[x.model_dump(mode='json') for x in ranked], 'selection':selection.model_dump(mode='json'),
       'decisions':selection_decisions(ranked,selection,max_files=max_files,max_total_bytes=max_total_bytes)}
    return {'payload':p,'sha256':digest(p)}


def replay_selection(snapshot, *, max_files=None):
    from agent_core.codebase.model import RepositoryFileIndex, HybridSearchResponse
    from agent_core.codebase.retrieval_query import RetrievalQuery
    from agent_core.sdd.model import TaskDefinition
    from agent_core.codebase.hybrid_relevance import HybridRelevantFileSelector
    p=snapshot['payload'];require(snapshot['sha256']==digest(p) and p['schema']==1,'selection snapshot mismatch')
    require(max_files is None or type(max_files) is int and 1<=max_files<=32,'invalid replay file budget')
    class ReplaySelector(HybridRelevantFileSelector):
        def _build_final_ranking(self,eligible):
            self.ranked=super()._build_final_ranking(eligible);return self.ranked
    s=ReplaySelector(**p['selector_config'])
    args={'index':RepositoryFileIndex.model_validate(p['index']), 'hybrid_responses':[HybridSearchResponse.model_validate(x) for x in p['hybrid_responses']],
          'task':TaskDefinition.model_validate(p['task']), 'query_specs':[RetrievalQuery.model_validate(x) for x in p['query_specs']], 'max_total_bytes':p['max_total_bytes']}
    baseline=s.select(**args,max_files=p['max_files'])
    require(baseline.model_dump(mode='json')==p['selection'] and [x.model_dump(mode='json') for x in s.ranked]==p['ranked'],'native replay parity failed')
    require(selection_decisions(s.ranked,baseline,max_files=p['max_files'],max_total_bytes=p['max_total_bytes'])==p['decisions'],'replay decision parity failed')
    changed=s.select(**args,max_files=max_files if max_files is not None else p['max_files'])
    return baseline,changed,selection_decisions(s.ranked,changed,max_files=max_files if max_files is not None else p['max_files'],max_total_bytes=p['max_total_bytes'])
