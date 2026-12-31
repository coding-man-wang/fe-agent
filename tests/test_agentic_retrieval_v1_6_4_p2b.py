import asyncio
from pydantic import BaseModel, Field
import pytest

from agent_core.agentic_retrieval.shadow_surface import ShadowSurface, surface_diff, surface_metadata, input_identity


class Task(BaseModel):
    task_id: str = "CHANGE"


class Bundle(BaseModel):
    task: Task = Field(default_factory=Task)
    context: list[str] = Field(default_factory=lambda: ["a.ts"])


class Artifact(BaseModel):
    task_id: str = "INV"
    targets: list[str] = Field(default_factory=lambda: ["a.ts"])
    unresolved_questions: list[str] = Field(default_factory=list)


class Surface(BaseModel):
    task_id: str = "CHANGE"
    implementation_targets: list[str] = Field(default_factory=lambda: ["a.ts"])
    dependencies: list[str] = Field(default_factory=list)
    references: list[str] = Field(default_factory=list)
    tests: list[str] = Field(default_factory=list)
    create_files: list[str] = Field(default_factory=list)
    unresolved: list[str] = Field(default_factory=list)
    execution_disposition: str = "change_required"


class Resolver:
    def __init__(self, result=None, fail=False):
        self.calls = []
        self.result = result or Surface(implementation_targets=["b.ts"], tests=["test.ts"], create_files=["test.ts"])
        self.fail = fail

    async def resolve(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail:
            raise RuntimeError("fake failure")
        kwargs["bundle"].context.append("mutated copy")
        return self.result


def setup():
    shadow = ShadowSurface("a"*40)
    baseline = Artifact()
    candidate = Artifact(targets=["b.ts"])
    shadow.capture(baseline, candidate, revision=shadow.revision, run_id="run")
    args = dict(bundle=Bundle(), selection=Bundle(), investigations=[baseline],
                executions=[Artifact(task_id="EXEC")], expected_ids=["INV"],
                baseline=Surface(), resolver=Resolver(), assert_revision=lambda: None)
    args["baseline_inputs"] = input_identity(args["bundle"], args["selection"], args["investigations"], args["executions"])
    return shadow, args, candidate


def run(shadow, args):
    return asyncio.run(shadow.compare(**args))


def test_success_and_isolation():
    shadow, args, candidate = setup()
    report = run(shadow, args)
    assert report["comparable"] is True
    assert report["diff"]["implementation_targets"] == {"added":["b.ts"], "removed":["a.ts"], "shared":[]}
    assert report["diff"]["create_files"]["added"] == ["test.ts"]
    assert report["consumed_surface"] == "baseline"
    assert report["write_authorization_granted"] is False
    assert report["semantic_correctness_verified"] is False
    call = args["resolver"].calls[0]
    assert call["upstream_investigations"] == [candidate]
    assert call["upstream_investigations"][0] is not candidate
    assert call["upstream_executions"] == args["executions"]
    assert call["upstream_executions"][0] is not args["executions"][0]
    assert args["bundle"].context == ["a.ts"]
    assert args["baseline"].implementation_targets == ["a.ts"]


@pytest.mark.parametrize("expected", [[], ["INV", "OTHER"], ["OTHER"]])
def test_incomplete_upstream(expected):
    shadow, args, _ = setup()
    args["expected_ids"] = expected
    report = run(shadow, args)
    assert report["reason"] == "surface_upstream_incomplete"
    assert report["diff"] is None and not args["resolver"].calls


def test_duplicate_upstream():
    shadow, args, _ = setup()
    args["investigations"] *= 2
    assert run(shadow, args)["reason"] == "surface_upstream_incomplete"


def test_missing_candidate():
    shadow, args, _ = setup()
    shadow.invalidate("INV")
    assert run(shadow, args)["reason"] == "surface_candidate_unavailable"
    assert not args["resolver"].calls


def test_stale_baseline():
    shadow, args, _ = setup()
    args["investigations"][0].targets.append("changed")
    assert run(shadow, args)["reason"] == "surface_upstream_identity_mismatch"


def test_candidate_is_snapshot():
    shadow, args, candidate = setup()
    candidate.targets.append("changed")
    assert run(shadow, args)["comparable"]
    assert args["resolver"].calls[0]["upstream_investigations"][0].targets == ["b.ts"]


@pytest.mark.parametrize("revision,task_id,run_id,unresolved", [("bad","INV","run",[]),("a"*40,"OTHER","run",[]),("a"*40,"INV","",[]),("a"*40,"INV","run",["gap"])])
def test_invalid_capture(revision,task_id,run_id,unresolved):
    shadow = ShadowSurface("a"*40)
    with pytest.raises(ValueError):
        shadow.capture(Artifact(), Artifact(task_id=task_id, unresolved_questions=unresolved), revision=revision, run_id=run_id)


def test_resolver_failure():
    shadow,args,_ = setup()
    args["resolver"] = Resolver(fail=True)
    report = run(shadow,args)
    assert report["reason"] == "surface_shadow_failed"
    assert report["diff"] is None and report["resolver_invoked"]
    assert run(shadow,args)["reason"] == "surface_resolution_budget_exhausted"


def test_revision_changes_after_resolution():
    shadow,args,_ = setup()
    calls = []
    def check():
        calls.append(1)
        if len(calls)>1:
            raise ValueError("revision changed")
    args["assert_revision"] = check
    report = run(shadow,args)
    assert report["reason"] == "surface_shadow_failed" and report["diff"] is None


def test_wrong_surface_task():
    shadow,args,_ = setup()
    args["resolver"] = Resolver(Surface(task_id="OTHER"))
    assert run(shadow,args)["reason"] == "surface_task_identity_mismatch"


def test_unresolved_policy():
    shadow,args,_ = setup()
    args["resolver"] = Resolver(Surface(unresolved=["gap"]))
    args["fail_on_unresolved"] = True
    assert run(shadow,args)["reason"] == "surface_candidate_unresolved"


def test_resolution_budget():
    shadow,args,_ = setup()
    shadow.max_resolutions = 0
    assert run(shadow,args)["reason"] == "surface_resolution_budget_exhausted"
    assert not args["resolver"].calls


def test_deterministic_diff():
    a = surface_metadata(Surface(implementation_targets=["c.ts","a.ts"]))
    b = surface_metadata(Surface(implementation_targets=["b.ts","a.ts"]))
    assert surface_diff(a,b)["implementation_targets"] == {"added":["b.ts"],"removed":["c.ts"],"shared":["a.ts"]}


def test_baseline_input_changed():
    shadow,args,_ = setup()
    args["bundle"].context.append("changed")
    assert run(shadow,args)["reason"] == "surface_baseline_input_mismatch"
    assert not args["resolver"].calls


def test_missing_baseline_input_identity():
    shadow,args,_ = setup()
    args["baseline_inputs"] = None
    assert run(shadow,args)["reason"] == "surface_baseline_input_mismatch"
