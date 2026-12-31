"""Deterministic orchestration tests; no database behavior is inferred from these fakes."""
import asyncio
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock
from uuid import uuid4
import pytest
from apps.evaluation_api import service
from apps.evaluation_api.adapter import DatasetSnapshot, CaseSnapshot
from apps.evaluation_api.config import DEFAULT_URL, Settings
from apps.evaluation_api.errors import AppError
from apps.evaluation_api.schemas import ImportRequest

def test_validation_precedes_transaction(monkeypatch,tmp_path):
    trace=[]
    snapshot=DatasetSnapshot("fixture","fixture","a"*64,"fixture","b"*40,"fe-agent-v2",
        (CaseSnapshot("CASE-001","development","fixture requirement","fixture","b"*40,"c"*64),))
    ids=(uuid4(),uuid4(),True)
    class Session:
        @asynccontextmanager
        async def begin(self):
            trace.append("begin")
            try:
                yield
            except Exception:
                trace.append("rollback")
                raise
            else:
                trace.append("commit")
    def fake_loader(*args):
        trace.append("validate")
        return snapshot
    async def fake_insert(s):
        assert s is snapshot
        trace.append("insert")
        return ids
    class Repo:
        def __init__(self, session): pass
        insert_snapshot=staticmethod(fake_insert)
    monkeypatch.setattr(service,"load_snapshot",fake_loader)
    monkeypatch.setattr(service,"DatasetRepository",Repo)
    async def run():
        return await service.DatasetService(Settings(DEFAULT_URL,tmp_path),Session(),asyncio.Semaphore(2)).import_dataset(
            ImportRequest(source_key="fe-agent-v2"))
    result=asyncio.run(run())
    assert result.created and result.case_count==1
    assert trace==["validate","begin","insert","commit"]

def test_invalid_source_never_begins_transaction(monkeypatch,tmp_path):
    class Session:
        def begin(self): raise AssertionError("invalid input must not start transaction")
    def invalid(*args): raise AppError(409,"dataset_rejected","invalid fixture")
    monkeypatch.setattr(service,"load_snapshot",invalid)
    async def run():
        return await service.DatasetService(Settings(DEFAULT_URL,tmp_path),Session(),asyncio.Semaphore(2)).import_dataset(
            ImportRequest(source_key="fe-agent-v2"))
    with pytest.raises(AppError) as err:
        asyncio.run(run())
    assert err.value.status==409
