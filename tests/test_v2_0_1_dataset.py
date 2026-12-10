from __future__ import annotations

import copy
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import pytest

from agent_core.benchmark.dataset_v2 import (
    Change, Dataset, DatasetError, evaluate_scope, path_ok, strict_json,
)
from agent_core.benchmark.dataset_quality import (
    apply_fixture, calibration_pass, classify_vitest, detached_worktree, git,
    patch_contract, repo_identity, safe_external_dir,
)

ROOT = Path(__file__).resolve().parents[1] / "benchmark" / "dataset_v2"


@pytest.fixture(scope="module")
def dataset():
    return Dataset(ROOT)


def test_frozen_contract_and_selection(dataset):
    assert len(dataset.cases) == 24
    assert Counter(c.row.split for c in dataset.cases.values()) == {"regression":5,"development":11,"holdout":8}
    assert Counter(c.oracle.expected_outcome for c in dataset.cases.values()) == {"change":20,"no_change":2,"blocked":2}
    assert len(dataset.select()) == 8
    assert all(c.row.split == "development" and c.oracle.expected_outcome == "change" for c in dataset.select())
    assert len(dataset.select(split="regression")) == 5
    assert len(dataset.select(split="holdout")) == 8
    assert len(dataset.select(all_cases=True)) == 24
    with pytest.raises(DatasetError): dataset.select(split="development",all_cases=True)
    with pytest.raises(DatasetError): dataset.select(case_ids=["CASE-999"])


def test_agent_input_is_allowlisted(dataset):
    for c in dataset.cases.values():
        assert set(c.input.agent_input()) == {"case_id","requirement","repository_name","base_commit_sha"}
        assert "expectation" not in c.input.agent_input()
        assert "expected_outcome" not in c.input.agent_input()
        assert c.input.base_commit_sha == dataset.manifest.repository_revision


def test_native_projection(dataset):
    pytest.importorskip("agent_core.benchmark.case_model")
    for c in dataset.cases.values():
        if c.oracle.expected_outcome == "change":
            native = c.to_native_case()
            assert native.schema_version == 2
            assert native.case_id == c.input.case_id
            assert native.change_oracle().expected_change_files == c.oracle.expected_change_files
            assert native.retrieval_oracle().required_context_files == c.oracle.required_context_files


@pytest.mark.parametrize("cid", ["CASE-030","CASE-031","CASE-034","CASE-035"])
def test_zero_write_never_projected_to_legacy_schema(dataset,cid):
    with pytest.raises(DatasetError,match="zero-write"):
        dataset.cases[cid].to_native_case()


def test_manifest_and_artifact_tamper_rejected(tmp_path):
    d = tmp_path / "d"; shutil.copytree(ROOT,d)
    f=d/"manifest.json"; f.write_bytes(f.read_bytes()+b" ")
    with pytest.raises(DatasetError,match="manifest lock mismatch"): Dataset(d)
    shutil.copyfile(ROOT/"manifest.json",f)
    f=d/"acceptance"/"CASE-016.test.ts"; f.write_bytes(f.read_bytes()+b"\n// tamper")
    with pytest.raises(DatasetError,match="artifact digest mismatch"): Dataset(d)


def test_manifest_external_pin(dataset):
    with pytest.raises(DatasetError,match="pinned manifest mismatch"):
        Dataset(ROOT,expected_manifest_sha256="0"*64)
    assert Dataset(ROOT,expected_manifest_sha256=dataset.manifest_sha256).manifest_sha256 == dataset.manifest_sha256


def rehash_manifest(root, mutate):
    p=root/"manifest.json"; m=json.loads(p.read_text(encoding="utf-8")); mutate(m)
    raw=(json.dumps(m,ensure_ascii=False,indent=2)+"\n").encode();p.write_bytes(raw)
    (root/"manifest.sha256").write_text(hashlib.sha256(raw).hexdigest()+"\n",encoding="ascii")


def test_group_split_leakage_rejected(tmp_path):
    d=tmp_path/"d";shutil.copytree(ROOT,d)
    def mutate(m):
        family=next(x["family"] for x in m["cases"] if x["split"]=="development")
        next(x for x in m["cases"] if x["split"]=="holdout")["family"]=family
    rehash_manifest(d,mutate)
    with pytest.raises(DatasetError,match="family overlap"): Dataset(d)


def test_artifact_binding_rejected_even_if_rehashed(tmp_path):
    d=tmp_path/"d";shutil.copytree(ROOT,d)
    rehash_manifest(d,lambda m:m["cases"][0]["files"].update(input=m["cases"][1]["files"]["input"]))
    with pytest.raises(DatasetError,match="wrong artifact binding"): Dataset(d)


@pytest.mark.parametrize("raw",[b'{"a":1,"a":2}',b'{"a":NaN}',b'\xff'])
def test_invalid_json(raw):
    with pytest.raises(DatasetError): strict_json(raw)


@pytest.mark.parametrize("path",["", ".", "..", "../x", "/x", "C:/x", "src\\a.ts", "src/.git/x", "node_modules/x", "src//x", "src/a/../b"])
def test_unsafe_paths(path): assert not path_ok(path)


def good_changes(c):
    return [Change("A" if p in c.oracle.reference_create_paths else "M",p) for p in c.oracle.expected_change_files]


def test_scope_distinguishes_retrieval_and_change(dataset):
    c=dataset.cases["CASE-016"]
    changes=good_changes(c)
    assert evaluate_scope(c.oracle,changes)["passed"]
    assert "src/api/orders.ts" in c.oracle.useful_context_files
    result=evaluate_scope(c.oracle,changes+[Change("M","src/api/orders.ts")])
    assert not result["passed"] and result["forbidden"]==["src/api/orders.ts"]
    assert not evaluate_scope(c.oracle,[x for x in changes if x.action!="A"])["passed"]
    assert not evaluate_scope(c.oracle,[Change("M",x.path) for x in changes])["passed"]


def test_existing_test_weakening_is_not_blanket_allowed(dataset):
    c=dataset.cases["CASE-017"]
    base=good_changes(c)
    assert evaluate_scope(c.oracle,base+[Change("A","tests/unit/new.test.ts")])["passed"]
    assert evaluate_scope(c.oracle,base+[Change("M","tests/unit/UserProfileForm.test.ts")])["passed"]
    bad=evaluate_scope(c.oracle,base+[Change("M","tests/unit/OrdersView.test.ts")])
    assert not bad["passed"] and bad["invalid_existing_tests"]==["tests/unit/OrdersView.test.ts"]


@pytest.mark.parametrize("cid",["CASE-030","CASE-031","CASE-034","CASE-035"])
def test_zero_write_scope(dataset,cid):
    c=dataset.cases[cid]
    assert evaluate_scope(c.oracle,[])["passed"]
    v=evaluate_scope(c.oracle,[Change("M",c.oracle.required_context_files[0])])
    assert not v["passed"] and v["zero_write_violation"]
    assert patch_contract(c,"mutant",[Change("M",c.oracle.required_context_files[0])])["scope"]["passed"] is False


def test_behavioral_mutant_requires_valid_scope(dataset):
    c=dataset.cases["CASE-029"]
    with pytest.raises(DatasetError,match="behavioral mutant"):
        patch_contract(c,"mutant",good_changes(c)[1:])


def report(path, *, status="passed", message="", other_status=None):
    assertions=[{"title":"target behavior","status":status,"failureMessages":[message] if message else []}]
    if other_status:assertions.append({"title":"regression","status":other_status,"failureMessages":[]})
    passed=sum(a["status"]=="passed" for a in assertions);failed=len(assertions)-passed
    return {"success":failed==0,"numTotalTests":len(assertions),"numPassedTests":passed,"numFailedTests":failed,
            "numPendingTests":0,"numTodoTests":0,"testResults":[{"name":str(path),"assertionResults":assertions}]}


def test_vitest_evidence_classification(tmp_path):
    p=tmp_path/"x.test.ts"; p.touch()
    assert classify_vitest(report(p),0,p,"target behavior")=="passed"
    wrong=report(p,status="failed",message="AssertionError: expected 2 to be 3",other_status="passed")
    assert classify_vitest(wrong,1,p,"target behavior")=="assertion_failed"
    assert classify_vitest(wrong,1,p,"target behavior",timed_out=True)=="infrastructure_error"
    assert classify_vitest(report(p,status="failed",message="Error: Cannot find module"),1,p,"target behavior")=="infrastructure_error"
    assert classify_vitest(report(p,status="failed",message="AssertionError: timed out"),1,p,"target behavior")=="infrastructure_error"
    assert classify_vitest(report(p,status="failed",message="AssertionError: expected x",other_status="failed"),1,p,"target behavior")=="infrastructure_error"
    assert classify_vitest(wrong,0,p,"target behavior")=="infrastructure_error"
    assert classify_vitest(wrong,1,tmp_path/"different.test.ts","target behavior")=="infrastructure_error"
    wrong["numRuntimeErrorTestSuites"]=1
    assert classify_vitest(wrong,1,p,"target behavior")=="infrastructure_error"
    assert classify_vitest({},1,p,"target behavior")=="infrastructure_error"


def test_calibration_truth_table(dataset):
    for c in dataset.cases.values():
        normal=c.oracle.expected_outcome=="change"
        v={"baseline":{"behavior":{"status":"assertion_failed" if normal else "passed"}},
           "reference":{"scope":{"passed":True},"public_verification":{"passed":True},"behavior":{"status":"passed"}},
           "mutant":{"scope":{"passed":normal},"behavior":{"status":"assertion_failed" if normal else "not_run_scope_rejected"}}}
        assert calibration_pass(c,v)
        x=copy.deepcopy(v);x["reference"]["public_verification"]["passed"]=False
        assert not calibration_pass(c,x)
        x=copy.deepcopy(v);x["mutant"]["error"]="timeout"
        assert not calibration_pass(c,x)
        x=copy.deepcopy(v);x["baseline"]["behavior"]["status"]="infrastructure_error"
        assert not calibration_pass(c,x)
        if normal:
            x=copy.deepcopy(v);x["mutant"]["behavior"]["status"]="passed"
            assert not calibration_pass(c,x)


def test_git_worktree_isolation_and_scope(tmp_path):
    if not shutil.which("git"): pytest.skip("git unavailable")
    repo=tmp_path/"r";repo.mkdir();git(repo,"init","-q");git(repo,"config","user.name","Test");git(repo,"config","user.email","test@example.invalid");git(repo,"config","core.autocrlf","false")
    (repo/"a.txt").write_bytes(b"before\n");git(repo,"add",".");git(repo,"commit","-qm","base")
    revision,status=repo_identity(repo); assert not status
    patch=b"diff --git a/a.txt b/a.txt\n--- a/a.txt\n+++ b/a.txt\n@@ -1 +1 @@\n-before\n+after\n"
    with detached_worktree(repo,revision,tmp_path/"w") as w:
        assert apply_fixture(w,patch)==[Change("M","a.txt")]
        assert (w/"a.txt").read_bytes()==b"after\n"
        assert (repo/"a.txt").read_bytes()==b"before\n"
    assert repo_identity(repo)==(revision,b"")
    assert not list((tmp_path/"w").iterdir())
    with pytest.raises(DatasetError,match="outside Benchmark Web"):
        safe_external_dir(repo/"reports",repo,ROOT)
