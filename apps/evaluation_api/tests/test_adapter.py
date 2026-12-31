from dataclasses import asdict
from pathlib import Path
import hashlib, json, os, shutil
import pytest
from fastapi.testclient import TestClient
from apps.evaluation_api.adapter import load_snapshot
from apps.evaluation_api.config import Settings, DEFAULT_URL
from apps.evaluation_api.errors import AppError
from apps.evaluation_api.main import create_app

@pytest.fixture
def dataset_dir():
    root = Settings.from_env().dataset_dir
    if not (root / "manifest.json").is_file():
        pytest.skip("Native dataset not installed; set EVAL_DATASET_DIR")
    pytest.importorskip("agent_core.benchmark.dataset_v2")
    return root

def test_real_projection(dataset_dir):
    s = load_snapshot(Settings(DEFAULT_URL, dataset_dir), "fe-agent-v2", None)
    from agent_core.benchmark.dataset_v2 import Dataset
    d = Dataset(dataset_dir)
    assert len(s.cases) == len(d.cases) == 24
    assert s.manifest_sha256 == d.manifest_sha256
    assert s.base_commit_sha == d.manifest.repository_revision
    from collections import Counter
    assert Counter(c.split for c in s.cases) == d.manifest.split_counts
    for c in s.cases:
        assert set(asdict(c)) == {"case_id","split","requirement","repository_name","base_commit_sha","input_digest"}
        assert c.requirement == d.cases[c.case_id].input.agent_input()["requirement"]
        assert len(c.input_digest) == 64

def test_digest_pin(dataset_dir):
    with pytest.raises(AppError, match="validation failed"):
        load_snapshot(Settings(DEFAULT_URL, dataset_dir), "fe-agent-v2", "0"*64)

def test_tampered_artifact(dataset_dir, tmp_path):
    d = tmp_path/"dataset"; shutil.copytree(dataset_dir,d)
    p = next((d/"inputs").glob("*.json"))
    p.write_bytes(p.read_bytes()+b" ")
    with pytest.raises(AppError, match="validation failed"):
        load_snapshot(Settings(DEFAULT_URL,d),"fe-agent-v2",None)

def test_tampered_manifest(dataset_dir, tmp_path):
    d = tmp_path/"dataset"; shutil.copytree(dataset_dir,d)
    p = d/"manifest.json"; p.write_bytes(p.read_bytes()+b" ")
    with pytest.raises(AppError, match="validation failed"):
        load_snapshot(Settings(DEFAULT_URL,d),"fe-agent-v2",None)

def test_duplicate_case_rejected(dataset_dir, tmp_path):
    d = tmp_path/"dataset"; shutil.copytree(dataset_dir,d)
    m = json.loads((d/"manifest.json").read_text(encoding="utf-8"))
    m["cases"][1]=m["cases"][0]
    raw=json.dumps(m,ensure_ascii=False).encode()
    (d/"manifest.json").write_bytes(raw)
    (d/"manifest.sha256").write_text(hashlib.sha256(raw).hexdigest())
    with pytest.raises(AppError, match="validation failed"):
        load_snapshot(Settings(DEFAULT_URL,d),"fe-agent-v2",None)

def test_linked_artifact(dataset_dir,tmp_path):
    d=tmp_path/"dataset"; shutil.copytree(dataset_dir,d)
    file=next((d/"inputs").glob("*.json"))
    original=dataset_dir/"inputs"/file.name; file.unlink()
    try:
        file.symlink_to(original)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable")
    with pytest.raises(AppError, match="Linked dataset"):
        load_snapshot(Settings(DEFAULT_URL,d),"fe-agent-v2",None)

def test_limits(dataset_dir):
    with pytest.raises(AppError, match="exceeds"):
        load_snapshot(Settings(DEFAULT_URL,dataset_dir,max_dataset_bytes=1),"fe-agent-v2",None)

def test_api_without_database(tmp_path):
    app=create_app(Settings(DEFAULT_URL,tmp_path/"absent"))
    with TestClient(app,base_url="http://localhost") as client:
        assert client.get("/api/v1/health/live").status_code==200
        assert client.get("/api/v1/dataset-sources").json()[0]["available"] is False
        assert client.post("/api/v1/datasets/import",json={"source_key":"../escape"}).status_code==422
        assert client.post("/api/v1/datasets/import",json={"source_key":"unknown"}).status_code==404
        assert client.post("/api/v1/datasets/import",json={"source_key":"fe-agent-v2","path":"../../secret"}).status_code==422
        assert client.post("/api/v1/datasets/import",json={"source_key":"fe-agent-v2"},
                           headers={"Origin":"https://example.com"}).status_code==403
        assert client.get("/api/v1/datasets?limit=101").status_code==422

def test_unknown_source(tmp_path):
    with pytest.raises(AppError) as e:
        load_snapshot(Settings(DEFAULT_URL,tmp_path),"other",None)
    assert e.value.status==404
