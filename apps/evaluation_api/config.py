from dataclasses import dataclass
from pathlib import Path
import os
from dotenv import load_dotenv
from sqlalchemy.engine import make_url

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parents[1]
DEFAULT_URL = (
    "postgresql+asyncpg://eval_user:eval_local_only@127.0.0.1:55432/evaluation"
)


@dataclass(frozen=True)
class Settings:
    database_url: str
    dataset_dir: Path
    dataset_source_key: str = "fe-agent-v2"
    max_dataset_bytes: int = 50 * 1024 * 1024
    max_dataset_files: int = 2000

    def __post_init__(self):
        if make_url(self.database_url).drivername != "postgresql+asyncpg":
            raise ValueError("EVAL_DATABASE_URL must use postgresql+asyncpg")

    @classmethod
    def from_env(cls):
        load_dotenv(APP_DIR / ".env", override=False)  # NOT the Agent .env
        path = Path(
            os.getenv("EVAL_DATASET_DIR", str(REPO_ROOT / "benchmark" / "dataset_v2"))
        )
        if not path.is_absolute():
            path = REPO_ROOT / path
        return cls(os.getenv("EVAL_DATABASE_URL", DEFAULT_URL), path)
