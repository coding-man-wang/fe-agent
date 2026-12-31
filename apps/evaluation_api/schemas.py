from datetime import datetime
from typing import Generic, Literal, TypeVar
from uuid import UUID
from pydantic import BaseModel, ConfigDict, Field

Split = Literal["regression", "development", "holdout"]

class ImportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_key: str = Field(min_length=1, max_length=80, pattern=r"^[A-Za-z0-9_-]+$")
    expected_manifest_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

class SourceView(BaseModel):
    source_key: str
    available: bool
    display_name: str

class DatasetView(BaseModel):
    id: UUID
    dataset_key: str
    display_name: str
    created_at: datetime
    version_count: int

class VersionView(BaseModel):
    id: UUID
    dataset_id: UUID
    native_dataset_id: str
    manifest_sha256: str
    repository_name: str
    base_commit_sha: str
    case_count: int
    source_key: str
    import_status: str
    imported_at: datetime
    quality_status: Literal["unknown"] = "unknown"
    repository_validation: Literal["not_run"] = "not_run"

class VersionDetail(VersionView):
    splits: dict[str, int]

class ImportView(BaseModel):
    dataset_id: UUID
    version_id: UUID
    manifest_sha256: str
    case_count: int
    created: bool
    quality_status: Literal["unknown"] = "unknown"
    repository_validation: Literal["not_run"] = "not_run"

class CaseView(BaseModel):
    case_id: str
    dataset_version_id: UUID
    split: Split
    requirement: str | None
    repository_name: str
    base_commit_sha: str
    input_digest: str

T = TypeVar("T")
class Page(BaseModel, Generic[T]):
    items: list[T]
    total: int
    limit: int
    offset: int
