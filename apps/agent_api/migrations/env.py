from alembic import context
from sqlalchemy import create_engine
from weavefe_api.config import Settings
from weavefe_api.models import Base

def migrate(connection):
    context.configure(connection=connection, target_metadata=Base.metadata)
    with context.begin_transaction():
        context.run_migrations()

def run_migrations():
    supplied = context.config.attributes.get("connection")
    if supplied is not None:
        migrate(supplied)
    else:
        engine = create_engine(Settings.from_env().database_url)
        try:
            with engine.connect() as connection:
                migrate(connection)
        finally:
            engine.dispose()

if context.is_offline_mode():
    raise RuntimeError("本阶段仅支持连接真实数据库的迁移")
run_migrations()
