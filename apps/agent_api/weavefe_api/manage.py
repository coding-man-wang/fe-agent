"""显式版本迁移与幂等初始化。"""
from pathlib import Path
import argparse
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import Engine
from weavefe_api.config import Settings
from weavefe_api.models import Customer, Order

ROOT = Path(__file__).resolve().parents[1]
REVISION = "0001_business"
DEMO_ROWS = [
    ("林晓", 1299, "已完成"), ("陈晨", 580, "处理中"), ("王宁", 2460, "待支付"),
    ("周悦", 319, "已完成"), ("许凯", 890, "处理中"), ("赵颖", 1560, "已完成"),
]

def migrate(engine: Engine):
    cfg = Config(str(ROOT / "alembic.ini"))
    with engine.begin() as connection:
        cfg.attributes["connection"] = connection
        command.upgrade(cfg, "head")

def seed(engine: Engine):
    # 仅补齐不存在的固定演示记录，不覆盖用户已修改的数据。
    with engine.begin() as connection:
        for i, (name, amount, status) in enumerate(DEMO_ROWS, 1):
            cid = f"CUST-{1000+i}"
            connection.execute(insert(Customer).values(id=cid, name=name).on_conflict_do_nothing(index_elements=["id"]))
            connection.execute(insert(Order).values(id=f"ORD-{1000+i}", customer_id=cid, amount=amount, status=status).on_conflict_do_nothing(index_elements=["id"]))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["migrate", "seed", "migrate-seed"])
    args = parser.parse_args()
    engine = create_engine(Settings.from_env().database_url)
    try:
        if args.action in {"migrate", "migrate-seed"}:
            migrate(engine)
        if args.action in {"seed", "migrate-seed"}:
            seed(engine)
        print("数据库操作完成。")
    finally:
        engine.dispose()

if __name__ == "__main__":
    main()
