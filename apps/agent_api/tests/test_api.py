"""真实 PostgreSQL 集成测试：每次在随机 schema 内运行，绝不清空既有表。"""
import os
import uuid
from decimal import Decimal
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import IntegrityError
from weavefe_api.config import Settings
from weavefe_api.main import create_app
from weavefe_api.manage import migrate, seed

TOKEN = "test-" + "x"*48
AUTH = {"Authorization": f"Bearer {TOKEN}"}

@pytest.fixture
def pg():
    raw = os.environ.get("TEST_DATABASE_URL")
    if not raw:
        pytest.fail("必须配置 TEST_DATABASE_URL，测试不使用 SQLite 替代 PostgreSQL")
    url = make_url(raw)
    assert url.drivername == "postgresql+psycopg"
    admin = create_engine(url)
    schema = "test_" + uuid.uuid4().hex
    with admin.begin() as conn:
        conn.execute(text(f'CREATE SCHEMA "{schema}"'))
    engine = create_engine(url, connect_args={"options": f"-csearch_path={schema}"})
    try:
        yield url, engine
    finally:
        engine.dispose()
        with admin.begin() as conn:
            conn.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
        admin.dispose()

@pytest.fixture
def client(pg):
    url, engine = pg
    migrate(engine)
    seed(engine)
    with TestClient(create_app(Settings(url, TOKEN), engine=engine)) as c:
        yield c

def test_configuration_rejects_short_and_non_postgres():
    with pytest.raises(ValueError):
        Settings(make_url("postgresql+psycopg://localhost/db"), "weak")
    with pytest.raises(ValueError):
        Settings(make_url("sqlite:///demo.db"), TOKEN)

def test_database_not_migrated(pg):
    url, engine = pg
    with TestClient(create_app(Settings(url, TOKEN), engine=engine)) as c:
        assert c.get("/healthz/live").status_code == 200
        assert c.get("/healthz/ready").status_code == 503
        assert c.get("/api/orders").status_code == 503

def test_health_and_migration(client):
    assert client.get("/healthz/ready").json() == {"status": "ready", "revision": "0001_business"}
    assert "paths" in client.get("/openapi.json").json()

def test_seed_matches_existing_studio_and_filters(client):
    result = client.get("/api/orders").json()
    assert result["total"] == 6
    assert result["items"][0] == {"id": "ORD-1001", "customer": "林晓", "amount": 1299.0, "status": "已完成"}
    assert client.get("/api/orders", params={"status":"已完成"}).json()["total"] == 3
    assert client.get("/api/orders", params={"keyword":"ord-1002", "status":"处理中"}).json()["total"] == 1
    assert client.get("/api/orders", params={"keyword":"ord-1002", "status":"已完成"}).json()["total"] == 0
    assert client.get("/api/orders", params={"keyword":"林晓"}).json()["total"] == 1
    for q in ["%", "_", "' OR 1=1 --"]:
        assert client.get("/api/orders", params={"keyword":q}).json()["total"] == 0

def test_pagination_and_empty(client):
    page = client.get("/api/orders", params={"page":2,"page_size":2}).json()
    assert page["total"] == 6 and [i["id"] for i in page["items"]] == ["ORD-1003","ORD-1004"]
    assert client.get("/api/orders", params={"page":99}).json() == {"items": [], "total": 6, "page":99, "page_size":20}
    assert client.get("/api/orders", params={"page_size":101}).status_code == 422
    assert client.get("/api/orders", params={"status":"invalid"}).status_code == 422

def test_customers_and_details(client):
    assert client.get("/api/customers").json()["total"] == 6
    assert client.get("/api/customers", params={"keyword":"CUST-1001"}).json()["items"] == [{"id":"CUST-1001","name":"林晓"}]
    assert client.get("/api/customers/CUST-1001").json()["name"] == "林晓"
    assert client.get("/api/orders/ORD-1004").json()["customer"] == "周悦"
    assert client.get("/api/orders/no").status_code == 404

def test_auth_and_validation(client):
    assert client.get("/api/auth/me").status_code == 401
    assert client.get("/api/auth/me", headers={"Authorization":"Bearer wrong"}).status_code == 401
    assert client.get("/api/auth/me", headers=AUTH).json() == {"role":"admin"}
    assert client.post("/api/customers", json={"id":"CUST-TEST", "name":"测试"}).status_code == 401
    assert client.patch("/api/orders/ORD-1001/status", json={"status":"处理中"}).status_code == 401
    assert client.post("/api/customers", headers=AUTH, json={"id":"../a", "name":" "}).status_code == 422
    assert client.patch("/api/orders/ORD-1001/status", headers=AUTH, json={"status":"bad"}).status_code == 422

def test_persistent_create_conflict_update_and_seed(client, pg):
    url, engine = pg
    customer = {"id":"CUST-TEST", "name":"测试客户"}
    assert client.post("/api/customers", headers=AUTH, json=customer).status_code == 201
    assert client.post("/api/customers", headers=AUTH, json=customer).status_code == 409
    order = {"id":"ORD-TEST", "customer_id":"CUST-TEST", "amount":"12.34", "status":"待支付"}
    assert client.post("/api/orders", headers=AUTH, json={**order, "customer_id":"gone"}).status_code == 404
    for value in ["-1", "12.345", "10000000000", "NaN"]:
        assert client.post("/api/orders", headers=AUTH, json={**order, "amount":value}).status_code == 422
    assert client.post("/api/orders", headers=AUTH, json=order).status_code == 201
    assert client.post("/api/orders", headers=AUTH, json=order).status_code == 409
    assert client.patch("/api/orders/ORD-1001/status", headers=AUTH, json={"status":"处理中"}).status_code == 200
    # 重跑迁移与种子不会覆盖已修改的业务状态或复制记录。
    migrate(engine)
    seed(engine)
    with engine.connect() as conn:
        assert conn.execute(text("SELECT amount FROM orders WHERE id='ORD-TEST'")).scalar_one() == Decimal("12.34")
    with TestClient(create_app(Settings(url, TOKEN), engine=engine)) as restarted:
        assert restarted.get("/api/orders").json()["total"] == 7
        assert restarted.get("/api/orders/ORD-1001").json()["status"] == "处理中"
        assert restarted.get("/api/orders/ORD-TEST").json()["amount"] == 12.34

def test_database_constraints(pg, client):
    _, engine = pg
    for sql in [
        "UPDATE orders SET amount=-1 WHERE id='ORD-1001'",
        "UPDATE orders SET status='invalid' WHERE id='ORD-1001'",
        "UPDATE orders SET customer_id='invalid' WHERE id='ORD-1001'",
    ]:
        with pytest.raises(IntegrityError):
            with engine.begin() as conn:
                conn.execute(text(sql))

def test_no_unimplemented_agent_endpoint(client):
    assert client.post("/api/agent/runs", json={"task":"test"}).status_code == 404
