"""Opt-in actual PostgreSQL tests. Requires a new dedicated *_test database."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import asyncio, hashlib, json, os, shutil, subprocess, sys
from uuid import uuid4
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text, select, func
from sqlalchemy.engine import make_url
from sqlalchemy.exc import IntegrityError
from apps.evaluation_api.config import Settings, APP_DIR, REPO_ROOT
from apps.evaluation_api.adapter import load_snapshot
from apps.evaluation_api.db import create_database
from apps.evaluation_api.main import create_app
from apps.evaluation_api.models import DatasetRow, DatasetVersionRow, DatasetCaseRow
from apps.evaluation_api.repository import DatasetRepository

@pytest.fixture(scope="module")
def settings():
    url = os.environ.get("EVAL_TEST_DATABASE_URL")
    if not url:
        pytest.skip("Set EVAL_TEST_DATABASE_URL to a new dedicated *_test database")
    if not (make_url(url).database or "").endswith("_test"):
        pytest.fail("Refusing integration test: database name must end in _test")
    root=Settings.from_env().dataset_dir
    if not (root/"manifest.json").is_file():
        pytest.skip("Native dataset missing")
    pytest.importorskip("agent_core.benchmark.dataset_v2")
    s=Settings(url,root)
    async def assert_empty():
        engine,_=create_database(s)
        try:
            async with engine.connect() as conn:
                names=(await conn.execute(text("SELECT tablename FROM pg_tables WHERE schemaname='public'"))).scalars().all()
                assert not names, "Tests require an empty dedicated database; existing tables will not be deleted"
        finally: await engine.dispose()
    asyncio.run(assert_empty())
    env={**os.environ,"EVAL_DATABASE_URL":url}
    subprocess.run([sys.executable,"-m","alembic","-c",str(APP_DIR/"alembic.ini"),"upgrade","head"],
                   cwd=REPO_ROOT,env=env,check=True)
    return s

def test_full_database_lifecycle(settings,tmp_path):
    base="/api/v1"
    snap=load_snapshot(settings,settings.dataset_source_key,None)
    body={"source_key":settings.dataset_source_key,"expected_manifest_sha256":snap.manifest_sha256}
    with TestClient(create_app(settings),base_url="http://localhost") as client:
        assert client.get(base+"/health/ready").status_code==200
        # Initial racing import, not just racing reads of an existing version.
        with ThreadPoolExecutor(max_workers=2) as executor:
            results=list(executor.map(lambda _: client.post(base+"/datasets/import",json=body),range(2)))
        assert sorted(r.status_code for r in results)==[200,201], [r.text for r in results]
        info=results[0].json(); other=results[1].json()
        assert info["version_id"]==other["version_id"]
        assert info["case_count"]==len(snap.cases)
        did,vid=info["dataset_id"],info["version_id"]
        assert client.post(base+"/datasets/import",json=body).status_code==200
        assert client.get(base+"/datasets").json()["total"]==1
        assert client.get(base+f"/datasets/{did}/versions").json()["total"]==1
        details=client.get(base+f"/dataset-versions/{vid}").json()
        from collections import Counter
        assert details["splits"]==Counter(c.split for c in snap.cases)
        assert details["quality_status"]=="unknown"
        cases=client.get(base+f"/dataset-versions/{vid}/cases?split=development&limit=2").json()
        assert len(cases["items"])==2 and cases["total"]==details["splits"]["development"]
        expected={"case_id","dataset_version_id","split","requirement","repository_name","base_commit_sha","input_digest"}
        assert set(cases["items"][0])==expected
        holdout=client.get(base+f"/dataset-versions/{vid}/cases?split=holdout").json()
        assert all(c["requirement"] is None for c in holdout["items"])
        cid=holdout["items"][0]["case_id"]
        assert client.get(base+f"/dataset-versions/{vid}/cases/{cid}").json()["requirement"] is None
        assert client.get(base+f"/dataset-versions/{uuid4()}").status_code==404
        assert client.get(base+f"/dataset-versions/{vid}/cases/UNKNOWN").status_code==404
        assert client.post(base+"/datasets/import",json={**body,"expected_manifest_sha256":"0"*64}).status_code==409
        assert client.get(base+f"/datasets/{did}/versions").json()["total"]==1
    # Restart app, confirm actual DB persists. Create a new valid manifest fixture differing only in notes.
    changed=tmp_path/"dataset"; shutil.copytree(settings.dataset_dir,changed)
    m=json.loads((changed/"manifest.json").read_text(encoding="utf-8"))
    m["notes"]["evaluation_v01_test"]="synthetic version fixture"
    raw=json.dumps(m,ensure_ascii=False,indent=2).encode()
    (changed/"manifest.json").write_bytes(raw)
    (changed/"manifest.sha256").write_text(hashlib.sha256(raw).hexdigest(),encoding="ascii")
    with TestClient(create_app(replace(settings,dataset_dir=changed)),base_url="http://localhost") as client:
        assert client.get(base+f"/dataset-versions/{vid}").status_code==200
        second=client.post(base+"/datasets/import",json={"source_key":settings.dataset_source_key})
        assert second.status_code==201,second.text
        assert second.json()["dataset_id"]==did and second.json()["version_id"]!=vid
        assert client.get(base+f"/datasets/{did}/versions").json()["total"]==2
        assert client.get(base+f"/dataset-versions/{vid}").json()["manifest_sha256"]==snap.manifest_sha256
    # Repository transaction rollback on constraint failure after parent inserts.
    # This is a deliberately invalid repository-level fixture, not a native dataset.
    async def rollback():
        engine,factory=create_database(settings)
        try:
            async with factory() as sess:
                before=(await sess.execute(select(func.count()).select_from(DatasetVersionRow))).scalar_one()
            invalid=replace(snap,dataset_key="rollback-test",manifest_sha256="f"*64,
                            cases=(snap.cases[0],replace(snap.cases[1],case_id=snap.cases[0].case_id)))
            async with factory() as sess:
                with pytest.raises(IntegrityError):
                    async with sess.begin():
                        await DatasetRepository(sess).insert_snapshot(invalid)
            async with factory() as sess:
                after=(await sess.execute(select(func.count()).select_from(DatasetVersionRow))).scalar_one()
                assert before==after
                assert (await sess.execute(select(func.count()).select_from(DatasetRow)
                    .where(DatasetRow.dataset_key=="rollback-test"))).scalar_one()==0
                assert (await sess.execute(select(func.count()).select_from(DatasetCaseRow))).scalar_one()==2*len(snap.cases)
        finally:
            await engine.dispose()
    asyncio.run(rollback())
