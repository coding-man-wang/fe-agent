"""Create immutable dataset versions and safe case projections."""
from alembic import op
import sqlalchemy as sa
revision = "eval_0001"
down_revision = None
branch_labels = None
depends_on = None

def upgrade():
    op.create_table("eval_datasets",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("dataset_key", sa.String(160), nullable=False, unique=True),
        sa.Column("display_name", sa.String(160), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False))
    op.create_table("eval_dataset_versions",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("dataset_id", sa.Uuid(), sa.ForeignKey("eval_datasets.id", ondelete="RESTRICT"), nullable=False),
        sa.Column("native_dataset_id", sa.String(160), nullable=False),
        sa.Column("manifest_sha256", sa.String(64), nullable=False),
        sa.Column("repository_name", sa.String(160), nullable=False),
        sa.Column("base_commit_sha", sa.String(64), nullable=False),
        sa.Column("case_count", sa.Integer(), nullable=False),
        sa.Column("source_key", sa.String(80), nullable=False),
        sa.Column("import_status", sa.String(32), nullable=False),
        sa.Column("imported_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.UniqueConstraint("dataset_id", "manifest_sha256", name="uq_eval_dataset_digest"),
        sa.CheckConstraint("case_count > 0", name="ck_eval_version_case_count"),
        sa.CheckConstraint("length(manifest_sha256) = 64", name="ck_eval_version_digest_len"))
    op.create_index("ix_eval_dataset_versions_dataset_id", "eval_dataset_versions", ["dataset_id"])
    op.create_table("eval_dataset_cases",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("dataset_version_id", sa.Uuid(), sa.ForeignKey("eval_dataset_versions.id", ondelete="RESTRICT"), nullable=False),
        sa.Column("case_id", sa.String(80), nullable=False),
        sa.Column("split", sa.String(20), nullable=False),
        sa.Column("requirement", sa.Text(), nullable=False),
        sa.Column("repository_name", sa.String(160), nullable=False),
        sa.Column("base_commit_sha", sa.String(64), nullable=False),
        sa.Column("input_digest", sa.String(64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.UniqueConstraint("dataset_version_id", "case_id", name="uq_eval_version_case"),
        sa.CheckConstraint("split IN ('regression','development','holdout')", name="ck_eval_case_split"),
        sa.CheckConstraint("length(input_digest) = 64", name="ck_eval_case_digest_len"))
    op.create_index("ix_eval_cases_version_split", "eval_dataset_cases", ["dataset_version_id", "split"])

def downgrade():
    op.drop_table("eval_dataset_cases")
    op.drop_table("eval_dataset_versions")
    op.drop_table("eval_datasets")
