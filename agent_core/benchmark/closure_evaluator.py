"""Offline v1.6.5 evaluation; compare the same accepted evidence, not two retrievals."""
from .agentic_quality_evaluator import evaluate, metrics, require


def evaluate_closure(rows, oracle, *, expected_inventory=None):
    quality=evaluate(rows,oracle,expected_inventory=expected_inventory)
    a,b=set(),set(); paired=0; tasks=[]; review_tokens=0; review_ms=0; unknown_usage=0; test_reviews=[]
    for row in rows:
        if 'artifact_pair' in row:
            audit=row.get('closure_review')
            if audit is None:
                require(not row.get('artifact_ready'),'ready candidate missing closure audit')
                tasks.append({'task_id':row['task_id'],'status':'audit_unavailable'}); continue
            require(audit.get('schema_version')==1 and audit.get('semantic_correctness_verified') is False and audit.get('write_authorization_granted') is False,'invalid closure audit')
            before,after=audit.get('control'),audit.get('treatment')
            require((audit['status']=='passed')==bool(after),'review status mismatch')
            require((after is not None)==bool(row.get('artifact_ready')),'readiness mismatch')
            pair=row['artifact_pair']
            if pair['comparable']:
                c=pair['candidate'];require(after is not None and after['sha256']==c['accepted_report_sha256'] and after['roles']==c['roles'],'review/accepted report mismatch')
            if before and after and pair['comparable']:
                for p in (before,after):
                    require(set(p['targets'])=={k for k,v in p['roles'].items() if v=='candidate_target'},'inconsistent reviewed roles')
                require(before['roles'].keys()==after['roles'].keys(),'review changed evidence path inventory')
                a.update(before['targets']);b.update(after['targets']);paired+=1
            usage=audit.get('review_usage') or {}
            if usage.get('called'):
                if usage.get('usage_complete') and type(usage.get('reported_tokens')) is int:
                    review_tokens+=usage['reported_tokens']
                else: unknown_usage+=1
            review_ms+=usage.get('elapsed_ms',0)
            tasks.append({'task_id':row['task_id'],'status':audit['status'],'reason':audit.get('reason'),'missing_required':audit.get('missing_required'),
                          'control_targets':before['targets'] if before else None,'treatment_targets':after['targets'] if after else None})
        else:
            tr=row.get('test_obligation_review')
            if tr:
                test_reviews.append({'task_id':row['task_id'],**tr})
    am=metrics(a,oracle['required_targets']) if paired else None
    bm=metrics(b,oracle['required_targets']) if paired else None
    quality['closure']={'scope':'same_accepted_report_post_review','paired_count':paired,'tasks':tasks,'control_paired_subset':am,'treatment_paired_subset':bm,
                        'role_recall_delta':bm['recall']-am['recall'] if paired else None,
                        'review_tokens_known':review_tokens,'review_usage_complete':unknown_usage==0,'review_elapsed_ms':round(review_ms,2),
                        'test_obligation_reviews':test_reviews,'semantic_correctness_verified':False,'write_authorization_granted':False,
                        'limitations':['shared factual investigation cost counted once in P2c; review tokens separate','case-level role proxy, not task-level oracle','test plans not executed','not a production execution authorization']}
    return quality
