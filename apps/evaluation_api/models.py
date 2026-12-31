from datetime import datetime
from uuid import UUID, uuid4
from sqlalchemy import CheckConstraint, DateTime, ForeignKey, Index, Integer, String, Text, UniqueConstraint, Uuid, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

class Base(DeclarativeBase):
    pass

class DatasetRow(Base):
    __tablename__ = "eval_datasets"
    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    dataset_key: Mapped[str] = mapped_column(String(160), unique=True, nullable=False)
    display_name: Mapped[str] = mapped_column(String(160), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

class DatasetVersionRow(Base):
    __tablename__ = "eval_dataset_versions"
    __table_args__ = (
        UniqueConstraint("dataset_id", "manifest_sha256", name="uq_eval_dataset_digest"),
        CheckConstraint("case_count > 0", name="ck_eval_version_case_count"),
        CheckConstraint("length(manifest_sha256) = 64", name="ck_eval_version_digest_len"),
    )
    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    dataset_id: Mapped[UUID] = mapped_column(ForeignKey("eval_datasets.id", ondelete="RESTRICT"), index=True)
    native_dataset_id: Mapped[str] = mapped_column(String(160), nullable=False)
    manifest_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    repository_name: Mapped[str] = mapped_column(String(160), nullable=False)
    base_commit_sha: Mapped[str] = mapped_column(String(64), nullable=False)
    case_count: Mapped[int] = mapped_column(Integer, nullable=False)
    source_key: Mapped[str] = mapped_column(String(80), nullable=False)
    import_status: Mapped[str] = mapped_column(String(32), nullable=False)
    imported_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

class DatasetCaseRow(Base):
    __tablename__ = "eval_dataset_cases"
    __table_args__ = (
        UniqueConstraint("dataset_version_id", "case_id", name="uq_eval_version_case"),
        Index("ix_eval_cases_version_split", "dataset_version_id", "split"),
        CheckConstraint("split IN ('regression','development','holdout')", name="ck_eval_case_split"),
        CheckConstraint("length(input_digest) = 64", name="ck_eval_case_digest_len"),
    )
    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    dataset_version_id: Mapped[UUID] = mapped_column(ForeignKey("eval_dataset_versions.id", ondelete="RESTRICT"))
    case_id: Mapped[str] = mapped_column(String(80), nullable=False)
    split: Mapped[str] = mapped_column(String(20), nullable=False)
    requirement: Mapped[str] = mapped_column(Text, nullable=False)
    repository_name: Mapped[str] = mapped_column(String(160), nullable=False)
    base_commit_sha: Mapped[str] = mapped_column(String(64), nullable=False)
    input_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
