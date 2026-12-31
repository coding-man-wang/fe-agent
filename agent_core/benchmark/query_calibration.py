"""Experiment-only lexical query augmentation and read-only recall diagnostics.
No Oracle, case ID, repository lookup, or per-case mapping in query construction.
Native search/ranking remains unchanged. No semantic translation is attempted.
"""
from __future__ import annotations
import re
from collections import Counter
from agent_core.benchmark.dataset_v2 import require

# Match existing source-style tokens embedded in Chinese prose, not arbitrary
# Chinese-to-English guesses. Preserve explicit paths (including create targets).
PATH = re.compile(r'(?<![A-Za-z0-9_./-])(?:[A-Za-z0-9_@.-]+/)+[A-Za-z0-9_.-]+\.(?:vue|tsx?|jsx?|json|css|md)(?![A-Za-z0-9_.-])',re.I)
WORD = re.compile(r'[A-Za-z_][A-Za-z0-9_]*')
NEG = re.compile(r'(?:不修改|不要修改|不得修改|禁止修改|不新增|不要新增|不得新增|禁止新增|保持[^，,；;。]*不变|不得覆盖|不修改|无需修改|不需要修改)')
STOP = frozenset('a an the and or of to in on for with by from as is are be not no true false none all repository investigation number string boolean undefined null'.split())
# Short identifiers and generic language/type words are excluded by this
# heuristic; this can miss valid short symbols, which is an explicit limitation.


def positive_text(text: str) -> list[str]:
    """Keep affirmative clauses; exclude explicit modification-prohibition suffixes.
    This is a lexical heuristic, not a complete natural-language policy parser.
    """
    result=[]
    for clause in re.split(r'[。；;\n]+',text):
        m=NEG.search(clause)
        prefix=clause[:m.start()] if m else clause
        if prefix.strip(' ，,'):
            result.append(prefix.strip(' ，,'))
    return result


def extract_terms(text: str) -> list[tuple[str,str]]:
    paths=[]; symbols=[]; words=[]
    for clause in positive_text(text):
        for m in PATH.finditer(clause):
            paths.append((m.group(),'module'))
        # Path segments are not separate technical tokens; explicit paths rank first.
        remainder=PATH.sub(' ',clause)
        for m in WORD.finditer(remainder):
            word=m.group(); low=word.lower()
            if len(word)<3 or low in STOP: continue
            if re.search(r'[a-z][A-Z]|_',word):
                symbols.append((word,'token'))
            else:
                words.append((word,'token'))
    seen=set(); out=[]
    for term,kind in paths+symbols+words:
        if term.casefold() not in seen:
            seen.add(term.casefold()); out.append((term,kind))
    return out


class TokenQueryBuilder:
    """Wrapper: reserve most of the same query budget for exact-friendly terms.
    Preserve at least one original query (when budget>=2). No extra searches.
    Source attribution is preserved, and duplicate evidence is merged.
    """
    def __init__(self,inner,max_queries):
        self.inner,self.max_queries=inner,max_queries

    def build(self,*,task,raw_requirement=None,requirement_spec=None):
        from agent_core.codebase.retrieval_query import RetrievalQuery
        base=self.inner.build(task=task,raw_requirement=raw_requirement,requirement_spec=requirement_spec)
        # Only user-provided affirmative text in this ablation; no changes to SDD.
        # Future semantic/LLM rewrite must be a separate experimental variable.
        terms=extract_terms(raw_requirement or '')
        if not terms: return base
        limit=self.max_queries if self.max_queries==1 else self.max_queries-1
        out=[]; seen=set()
        for text,kind in terms[:limit]:
            out.append(RetrievalQuery(text=text,sources=['raw_requirement'],kinds=[kind],intents=['implementation_location']))
            seen.add(text.casefold())
        for q in base:
            if q.text.casefold() in seen:
                # Merge provenance rather than counting a duplicate query twice.
                i=next(i for i,x in enumerate(out) if x.text.casefold()==q.text.casefold())
                old=out[i]
                out[i]=old.model_copy(update={k:list(dict.fromkeys(getattr(old,k)+getattr(q,k))) for k in ('sources','kinds','intents')})
                continue
            if len(out)<self.max_queries:
                out.append(q);seen.add(q.text.casefold())
        return out


def native_components(strategy,max_queries):
    """Instrument original ExactCodeSearcher and selector without re-searching
    or changing ordering, scores, candidate pool, or selection budget."""
    from agent_core.codebase.exact_search import ExactCodeSearcher
    from agent_core.codebase.hybrid_relevance import HybridRelevantFileSelector
    from agent_core.codebase.hybrid_retrieval import HybridRetriever
    from agent_core.artifacts.query_builder import ArtifactAwareRetrievalQueryBuilder
    trace=[]; pending=[]
    class TracedExact(ExactCodeSearcher):
        def search(self,index,query,**kwargs):
            r=super().search(index,query,**kwargs)
            pending.append({'query':query,'scanned_files':r.scanned_files,'matched_files':r.matched_files,
                'returned_paths':[x.relative_path for x in r.results]})
            return r
    class TracedFusion(HybridRetriever):
        def fuse(self,*,query,lexical,semantic):
            require(bool(pending) and pending[-1]['query']==query,'fusion trace query mismatch')
            result=super().fuse(query=query,lexical=lexical,semantic=semantic)
            pending[-1]['semantic_chunks']=[{'path':x.chunk.relative_path,'chunk_id':x.chunk.chunk_id,'score':x.score} for x in semantic.results]
            pending[-1]['semantic_paths']=list(dict.fromkeys(x.chunk.relative_path for x in semantic.results))
            pending[-1]['fused_paths']=[x.relative_path for x in result.candidates]
            return result
    class TracedSelector(HybridRelevantFileSelector):
        def _build_final_ranking(self,eligible):
            self.ranked=super()._build_final_ranking(eligible)
            return self.ranked
        def select(self,*,index,hybrid_responses,task,**kwargs):
            s=super().select(index=index,hybrid_responses=hybrid_responses,task=task,**kwargs)
            candidates=sorted({x.relative_path for r in hybrid_responses for x in r.candidates})
            require(len(candidates)==s.candidate_count,'candidate trace mismatch')
            from agent_core.benchmark.retrieval_replay import snapshot_selection
            snapshot=snapshot_selection(index=index,hybrid_responses=hybrid_responses,task=task,query_specs=kwargs.get('query_specs'),selector=self,ranked=self.ranked,selection=s,max_files=kwargs.get('max_files',8),max_total_bytes=kwargs.get('max_total_bytes',200000))
            trace.append({'selection_snapshot':snapshot,'task_id':task.task_id,'task_type':task.task_type,'queries':list(pending),
                          'candidate_paths':candidates,'selected_paths':[x.relative_path for x in s.selected_files],
                          'skipped_by_budget':list(s.skipped_by_budget),'skipped_non_indexable':list(s.skipped_non_indexable)})
            pending.clear()
            return s
    builder=ArtifactAwareRetrievalQueryBuilder(max_queries=max_queries)
    if strategy=='token_enhanced': builder=TokenQueryBuilder(builder,max_queries)
    return TracedExact(),TracedSelector(),builder,trace,TracedFusion()


def sanity_probe(index):
    """Positive control against a repository-derived existing source path.
    A separate searcher, no Oracle and no input to measured retrieval."""
    from agent_core.codebase.exact_search import ExactCodeSearcher
    candidates=sorted(f.relative_path for f in index.files if f.is_indexable and f.category=='source')
    require(bool(candidates),'sanity: no indexable source')
    target=candidates[0]
    response=ExactCodeSearcher().search(index,target,max_result=20)
    require(target in [x.relative_path for x in response.results],'sanity: exact source path not retrieved')
    return {'status':'passed','probe':'existing_source_path','indexed_files':index.indexable_files,'target':target}


def diagnose(case,capture,trace):
    """Only evaluator-side: identify losses before vs after selector. The
    lexical top-N boundary is part of candidate recall; no claim about all raw hits."""
    tasks=capture['task_retrievals']
    require(len(tasks)==len(trace),'trace task count mismatch')
    candidates=set(); selected=set(); lexical=set(); semantic=set(); query_hits=0; query_count=0; lexical_hits=0; semantic_hits=0
    for t,r in zip(tasks,trace):
        require(t['task_id']==r['task_id'] and t['task_type']==r['task_type'],'trace task identity mismatch')
        require(t['queries']==[q['query'] for q in r['queries']],'trace query order mismatch')
        require(t['candidate_count']==len(set(r['candidate_paths'])) and t['selected_count']==len(r['selected_paths']) and
                [x['relative_path'] for x in t['selected_files']]==r['selected_paths'] and set(r['selected_paths'])<=set(r['candidate_paths']), 'trace selection mismatch')
        if t['task_type'] not in ('investigation','code_change'):continue
        candidates.update(r['candidate_paths']);selected.update(r['selected_paths'])
        if all('fused_paths' in q for q in r['queries']):
            require(set(r['candidate_paths'])=={p for q in r['queries'] for p in q['fused_paths']},'candidate union mismatch')
        for q in r['queries']:
            lp=set(q['returned_paths']); sp=set(q.get('semantic_paths',[]))
            if 'fused_paths' in q: require(set(q['fused_paths'])==lp|sp,'fusion trace paths mismatch')
            lexical.update(lp);semantic.update(sp)
            query_count+=1;query_hits+=bool(lp or sp);lexical_hits+=bool(lp);semantic_hits+=bool(sp)
    required=set(case.oracle.required_context_files)
    require(bool(required),'required context oracle empty')
    miss=required-candidates; lost=(required&candidates)-selected
    from agent_core.benchmark.semantic_policy import noise_metrics
    noise=noise_metrics([q for t in trace if t['task_type'] in ('investigation','code_change') for q in t['queries']])
    return {**noise,'failure_stage':'no_candidates' if not candidates else 'candidate_recall_miss' if miss else 'selection_miss' if lost else 'required_covered',
        'query_count':query_count,'queries_with_hits':query_hits,'lexical_queries_with_hits':lexical_hits,'semantic_queries_with_hits':semantic_hits,
        'lexical_candidate_count':len(lexical),'semantic_candidate_count':len(semantic),'required_semantic_only_hits':len((required&semantic)-lexical),
        'required_semantic_only_paths':sorted((required&semantic)-lexical),'candidate_count':len(candidates),'selected_count':len(selected),
        'candidate_recall':len(required&candidates)/len(required),'selected_recall':len(required&selected)/len(required),
        'missed_at_candidate':sorted(miss),'lost_at_selection':sorted(lost)}
