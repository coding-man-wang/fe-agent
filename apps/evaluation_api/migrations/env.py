import asyncio
from alembic import context
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool
from apps.evaluation_api.config import Settings
from apps.evaluation_api.models import Base

def configure_connection(connection):
    context.configure(connection=connection, target_metadata=Base.metadata,
                      version_table="alembic_version_eval", compare_type=True)
    with context.begin_transaction():
        context.run_migrations()

def offline():
    context.configure(url=Settings.from_env().database_url, target_metadata=Base.metadata,
                      version_table="alembic_version_eval", literal_binds=True, dialect_opts={"paramstyle":"named"})
    with context.begin_transaction():
        context.run_migrations()

async def online():
    engine = create_async_engine(Settings.from_env().database_url, poolclass=NullPool, hide_parameters=True)
    try:
        async with engine.connect() as conn:
            await conn.run_sync(configure_connection)
    finally:
        await engine.dispose()

if context.is_offline_mode():
    offline()
else:
    asyncio.run(online())
