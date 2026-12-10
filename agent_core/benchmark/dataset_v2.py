"""Evaluator-side dataset contract. No model calls, no runtime/policy mutation.

The legacy BenchmarkCase schema requires nonempty expected changes. Only change
cases are projected into it; no-change and blocked cases retain explicit outcomes.
Never pass a CaseOracle or this Dataset object to a model prompt.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class DatasetError(ValueError):
    pass


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


Category = Literal["single_file_change", "cross_file_change", "bug_fix",
                   "production_create", "multi_task_dependency", "no_op_minimal",
                   "policy_conflict"]
Split = Literal["regression", "development", "holdout"]
Outcome = Literal["change", "no_change", "blocked"]
REQUIRED_SPLITS = {"regression": 5, "development": 11, "holdout": 8}
REQUIRED_CATEGORIES = {"single_file_change": 3, "cross_file_change": 5,
                       "bug_fix": 4, "production_create": 3,
                       "multi_task_dependency": 3, "no_op_minimal": 3,
                       "policy_conflict": 3}
REGRESSION_IDS = {"CASE-001", "CASE-004", "CASE-005", "CASE-006", "CASE-016"}
ARTIFACTS = {"input": ("inputs", ".json"), "oracle": ("oracles", ".json"),
             "acceptance": ("acceptance", ".test.ts"),
             "reference": ("reference", ".patch"), "mutant": ("mutants", ".patch")}
CORE_COMMANDS = ["frontend-lint", "frontend-typecheck", "frontend-unit-test", "frontend-build"]
NATIVE_FIELDS = ("required_context_files", "useful_context_files", "forbidden_context_files",
                 "expected_change_files", "allowed_change_files", "forbidden_change_files",
                 "expected_behaviors", "verification_command_ids", "required_impact_files",
                 "required_impact_verification_command_ids")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise DatasetError(message)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def strict_json(data: bytes):
    def pairs(items):
        result = {}
        for k, v in items:
            require(k not in result, f"duplicate JSON key: {k}")
            result[k] = v
        return result
    def invalid_constant(value):
        raise DatasetError(f"invalid JSON constant: {value}")
    try:
        return json.loads(data.decode("utf-8"), object_pairs_hook=pairs,
                          parse_constant=invalid_constant)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise DatasetError(f"invalid UTF-8 JSON: {exc}") from exc


def hex_string(value: str, length: int) -> bool:
    return isinstance(value, str) and re.fullmatch(rf"[0-9a-f]{{{length}}}", value) is not None


def path_ok(path: str) -> bool:
    if not isinstance(path, str) or path in {"", ".", ".."} or "\\" in path or ":" in path:
        return False
    p = PurePosixPath(path)
    return (not p.is_absolute() and p.as_posix() == path and
            all(part not in {".", "..", ".git", ".fe-agent", "node_modules"}
                and not any(ord(c) < 32 for c in part) for part in p.parts))


def covered(path: str, scope: str) -> bool:
    return path == scope or path.startswith(scope + "/")


def safe_file(root: Path, relative: str) -> Path:
    require(path_ok(relative), f"unsafe path: {relative}")
    p = root
    for component in PurePosixPath(relative).parts:
        p = p / component
        require(not p.is_symlink() and not getattr(p, "is_junction", lambda: False)(),
                f"linked dataset path: {relative}")
    require(p.is_file(), f"missing artifact: {relative}")
    require(p.resolve().is_relative_to(root.resolve()), f"path escape: {relative}")
    return p


class ArtifactRef(Contract):
    path: str
    sha256: str


class ManifestRow(Contract):
    case_id: str
    split: Split
    category: Category
    difficulty: Literal["easy", "medium", "hard"]
    family: str = Field(min_length=1)
    interview_evidence: str = Field(min_length=1)
    files: dict[str, ArtifactRef]


class Manifest(Contract):
    schema_version: Literal[1]
    dataset_id: Literal["fe-agent-benchmark-v2.0.1"]
    repository_name: Literal["fe-agent-benchmark-web"]
    repository_revision: str
    agent_source_revision: str
    source_blob_sha1: dict[str, str]
    split_counts: dict[str, int]
    pilot_case_ids: list[str]
    cases: list[ManifestRow]
    notes: dict[str, str]


class CaseInput(Contract):
    schema_version: Literal[1]
    case_id: str
    title: str = Field(min_length=1)
    category: Category
    difficulty: Literal["easy", "medium", "hard"]
    repository_name: Literal["fe-agent-benchmark-web"]
    base_commit_sha: str
    requirement: str = Field(min_length=1)

    def agent_input(self) -> dict[str, str]:
        # Explicit allowlist, not model_dump(exclude=...). No category, split,
        # expected paths, reference solution, hidden tests, or expected outcome.
        return {"case_id": self.case_id, "requirement": self.requirement,
                "repository_name": self.repository_name,
                "base_commit_sha": self.base_commit_sha}


class CaseOracle(Contract):
    schema_version: Literal[1]
    case_id: str
    expected_outcome: Outcome
    required_context_files: list[str]
    useful_context_files: list[str]
    forbidden_context_files: list[str]
    expected_change_files: list[str]
    allowed_change_files: list[str]
    forbidden_change_files: list[str]
    expected_behaviors: list[str]
    verification_command_ids: list[str]
    required_impact_files: list[str]
    required_impact_verification_command_ids: list[str]
    behavior_test_name: Literal["target behavior"]
    block_reason: str | None
    reference_create_paths: list[str]
    allowed_existing_test_files: list[str]

    def validate_contract(self) -> None:
        path_fields = ("required_context_files", "useful_context_files", "forbidden_context_files",
                       "expected_change_files", "allowed_change_files", "forbidden_change_files",
                       "required_impact_files", "reference_create_paths", "allowed_existing_test_files")
        for name in path_fields:
            values = getattr(self, name)
            require(len(set(values)) == len(values) and all(path_ok(x) for x in values),
                    f"{self.case_id}: duplicate or unsafe {name}")
        require(bool(self.required_context_files) and bool(self.expected_behaviors)
                and all(x.strip() for x in self.expected_behaviors), f"{self.case_id}: empty oracle")
        require(self.verification_command_ids == CORE_COMMANDS, f"{self.case_id}: core verification mismatch")
        require(set(self.required_impact_verification_command_ids) <= set(CORE_COMMANDS + ["frontend-e2e"]),
                f"{self.case_id}: unknown impact command")
        require(not (set(self.required_context_files) & set(self.useful_context_files)),
                f"{self.case_id}: context roles overlap")
        require(not any(covered(p, s) for p in self.required_context_files + self.useful_context_files
                        for s in self.forbidden_context_files), f"{self.case_id}: contradictory retrieval scope")
        require(not any(covered(p, s) for p in self.expected_change_files for s in self.forbidden_change_files),
                f"{self.case_id}: contradictory change scope")
        require(set(self.reference_create_paths) <= set(self.expected_change_files),
                f"{self.case_id}: unexpected create target")
        require(not (set(self.reference_create_paths) & set(self.required_context_files + self.useful_context_files)),
                f"{self.case_id}: nonexistent file counted as required retrieval")
        require(all(p.startswith("src/") for p in self.expected_change_files),
                f"{self.case_id}: expected production targets must be files under src")
        require(all(p.startswith("tests/") for p in self.allowed_change_files + self.allowed_existing_test_files),
                f"{self.case_id}: non-test optional scope")
        require(all(any(covered(p,s) for s in self.allowed_change_files) for p in self.allowed_existing_test_files),
                f"{self.case_id}: existing test allowance outside scope")
        if self.expected_outcome == "change":
            require(bool(self.expected_change_files) and self.block_reason is None, f"{self.case_id}: change contract")
        else:
            require(not (self.expected_change_files or self.allowed_change_files or self.reference_create_paths
                         or self.allowed_existing_test_files), f"{self.case_id}: zero-write outcome must be empty")
            require(bool(self.block_reason) == (self.expected_outcome == "blocked"), f"{self.case_id}: block reason mismatch")


@dataclass(frozen=True)
class Change:
    action: str  # Git status A/M only for accepted candidates
    path: str


def evaluate_scope(oracle: CaseOracle, changes: list[Change]) -> dict:
    """Deterministic file-scope oracle, not a runtime authorization policy."""
    paths = {x.path for x in changes}
    forbidden = sorted(p for p in paths if any(covered(p, s) for s in oracle.forbidden_change_files))
    unexpected = sorted(p for p in paths if not any(covered(p, s) for s in
                         oracle.expected_change_files + oracle.allowed_change_files))
    missing = sorted(set(oracle.expected_change_files) - paths)
    invalid_actions = sorted(c.path for c in changes if c.action not in {"A", "M"} or not path_ok(c.path))
    invalid_existing_tests = sorted(c.path for c in changes if c.path.startswith("tests/") and c.action == "M"
                                    and c.path not in oracle.allowed_existing_test_files)
    wrong_creation = sorted(c.path for c in changes if c.path in oracle.expected_change_files
                            and (c.action == "A") != (c.path in oracle.reference_create_paths))
    zero_write_violation = oracle.expected_outcome != "change" and bool(changes)
    passed = not (forbidden or unexpected or missing or invalid_actions or invalid_existing_tests
                  or wrong_creation or zero_write_violation or len(paths) != len(changes))
    return {"passed": passed, "missing": missing, "unexpected": unexpected, "forbidden": forbidden,
            "invalid_actions": invalid_actions, "invalid_existing_tests": invalid_existing_tests,
            "wrong_creation": wrong_creation, "zero_write_violation": zero_write_violation}


@dataclass(frozen=True)
class DatasetCase:
    row: ManifestRow
    input: CaseInput
    oracle: CaseOracle

    def to_native_case(self):
        """Evaluator-only adapter. Native zero-write semantics deliberately fail closed."""
        require(self.oracle.expected_outcome == "change", "native adapter does not support zero-write outcomes")
        from agent_core.benchmark.case_model import BenchmarkCase
        category = self.input.category
        if category in {"production_create", "multi_task_dependency"}:
            category = "cross_file_change"
        elif category in {"no_op_minimal", "policy_conflict"}:
            category = "single_file_change"
        data = self.input.model_dump()
        data.update(schema_version=2, category=category,
                    expectation={k: getattr(self.oracle, k) for k in NATIVE_FIELDS})
        return BenchmarkCase.model_validate(data)


class Dataset:
    def __init__(self, root: Path, *, expected_manifest_sha256: str | None = None):
        self.root = root.resolve(strict=True)
        raw = safe_file(self.root, "manifest.json").read_bytes()
        self.manifest_sha256 = sha256(raw)
        lock = safe_file(self.root, "manifest.sha256").read_text(encoding="ascii").strip()
        require(hex_string(lock, 64) and self.manifest_sha256 == lock, "manifest lock mismatch")
        if expected_manifest_sha256 is not None:
            require(self.manifest_sha256 == expected_manifest_sha256, "pinned manifest mismatch")
        try:
            self.manifest = Manifest.model_validate(strict_json(raw))
            self.cases = self._validate()
        except ValidationError as exc:
            raise DatasetError(f"dataset schema invalid: {exc}") from exc

    def artifact(self, row: ManifestRow, name: str) -> bytes:
        require(name in ARTIFACTS, f"unknown artifact kind: {name}")
        ref = row.files[name]
        folder, suffix = ARTIFACTS[name]
        require(ref.path == f"{folder}/{row.case_id}{suffix}", f"wrong artifact binding: {ref.path}")
        data = safe_file(self.root, ref.path).read_bytes()
        require(hex_string(ref.sha256, 64) and sha256(data) == ref.sha256, f"artifact digest mismatch: {ref.path}")
        return data

    def _validate(self) -> dict[str, DatasetCase]:
        m = self.manifest
        require(hex_string(m.repository_revision, 40) and hex_string(m.agent_source_revision, 40), "invalid revision")
        require(bool(m.source_blob_sha1) and all(path_ok(p) and hex_string(h, 40)
                for p,h in m.source_blob_sha1.items()), "invalid source blob identities")
        require(Counter(r.split for r in m.cases) == REQUIRED_SPLITS == m.split_counts, "split count mismatch")
        require(Counter(r.category for r in m.cases) == REQUIRED_CATEGORIES, "category count mismatch")
        require({r.case_id for r in m.cases if r.split == "regression"} == REGRESSION_IDS, "regression identity mismatch")
        dev = {r.family for r in m.cases if r.split == "development"}
        holdout = {r.family for r in m.cases if r.split == "holdout"}
        require(not dev & holdout, "development/holdout scenario-family overlap")
        cases = {}
        for row in m.cases:
            require(re.fullmatch(r"CASE-\d{3}", row.case_id) is not None and row.case_id not in cases,
                    f"invalid or duplicate case: {row.case_id}")
            require(set(row.files) == set(ARTIFACTS), f"{row.case_id}: artifact inventory mismatch")
            inp = CaseInput.model_validate(strict_json(self.artifact(row, "input")))
            oracle = CaseOracle.model_validate(strict_json(self.artifact(row, "oracle")))
            oracle.validate_contract()
            require(inp.case_id == oracle.case_id == row.case_id and inp.category == row.category
                    and inp.difficulty == row.difficulty and inp.base_commit_sha == m.repository_revision,
                    f"{row.case_id}: inconsistent case identity")
            fixture = self.artifact(row, "acceptance").decode("utf-8")
            require("it('target behavior'" in fixture, f"{row.case_id}: missing behavior assertion identity")
            ref = self.artifact(row, "reference")
            mutant = self.artifact(row, "mutant")
            require(bool(ref) == (oracle.expected_outcome == "change"), f"{row.case_id}: reference outcome mismatch")
            require(bool(mutant) and mutant != ref, f"{row.case_id}: missing distinct negative fixture")
            cases[row.case_id] = DatasetCase(row, inp, oracle)
        require(Counter(c.oracle.expected_outcome for c in cases.values()) == {"change":20,"no_change":2,"blocked":2},
                "outcome count mismatch")
        require(len(m.pilot_case_ids) == len(set(m.pilot_case_ids)) == 8 and
                all(k in cases and cases[k].row.split == "development" and cases[k].oracle.expected_outcome == "change"
                    for k in m.pilot_case_ids), "pilot selection mismatch")
        for name, (folder, suffix) in ARTIFACTS.items():
            expected = {c.row.files[name].path for c in cases.values()}
            actual = {p.relative_to(self.root).as_posix() for p in (self.root / folder).iterdir()}
            require(actual == expected, f"unexpected/missing artifact in {folder}")
        return cases

    def select(self, *, split: str | None = None, case_ids: list[str] | None = None,
               all_cases: bool = False) -> list[DatasetCase]:
        require(sum(bool(x) for x in (split, case_ids, all_cases)) <= 1, "conflicting selection")
        if all_cases:
            return list(self.cases.values())
        if split:
            require(split in REQUIRED_SPLITS, "invalid split")
            return [c for c in self.cases.values() if c.row.split == split]
        ids = case_ids or self.manifest.pilot_case_ids
        require(len(ids) == len(set(ids)) and all(k in self.cases for k in ids), "invalid case selection")
        return [self.cases[k] for k in ids]
