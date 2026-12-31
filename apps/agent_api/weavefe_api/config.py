"""运行配置：无默认密码，独立于 FE-Agent 的 .env。"""
import os
from dataclasses import dataclass, field
from sqlalchemy.engine import URL, make_url

@dataclass(frozen=True)
class Settings:
    database_url: URL
    admin_token: str = field(repr=False)
    docs_enabled: bool = True

    def __post_init__(self):
        if self.database_url.drivername != "postgresql+psycopg":
            raise ValueError("只支持 PostgreSQL + psycopg")
        if len(self.admin_token) < 32 or self.admin_token.startswith("replace-"):
            raise ValueError("ADMIN_TOKEN 必须为至少 32 字符的随机凭据")

    @classmethod
    def from_env(cls):
        raw = os.environ.get("DATABASE_URL")
        if raw:
            url = make_url(raw)
        else:
            password = os.environ.get("DB_PASSWORD", "")
            if not password or password.startswith("replace-"):
                raise ValueError("请配置 DB_PASSWORD")
            url = URL.create(
                "postgresql+psycopg", username=os.getenv("DB_USER", "weavefe_app"),
                password=password, host=os.getenv("DB_HOST", "127.0.0.1"),
                port=int(os.getenv("DB_PORT", "5432")), database=os.getenv("DB_NAME", "weavefe"),
            )
        return cls(url, os.getenv("ADMIN_TOKEN", ""), os.getenv("API_DOCS", "1") == "1")
