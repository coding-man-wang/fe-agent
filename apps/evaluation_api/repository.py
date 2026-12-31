"""SQLAlchemy queries; transaction ownership is the service layer's responsibility."""
from uuid import uuid4
from sqlalchemy import select, func, insert
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession
from .models import DatasetRow, DatasetVersionRow, DatasetCaseRow
from .adapter import DatasetSnapshot
from .errors import AppError

class DatasetRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def insert_snapshot(self, snapshot: DatasetSnapshot):
        # READ COMMITTED + unique keys: conflict waits for the winning transaction;
        # the next SELECT sees its committed row. Version and cases are one transaction.
        ins = pg_insert(DatasetRow).values(id=uuid4(), dataset_key=snapshot.dataset_key,
                                          display_name=snapshot.native_dataset_id)
        dataset_id = (await self.session.execute(ins.on_conflict_do_nothing(
            index_elements=[DatasetRow.dataset_key]).returning(DatasetRow.id))).scalar_one_or_none()
        if dataset_id is None:
            dataset_id = (await self.session.execute(select(DatasetRow.id).where(
                DatasetRow.dataset_key == snapshot.dataset_key))).scalar_one()
        stmt = pg_insert(DatasetVersionRow).values(
            id=uuid4(), dataset_id=dataset_id, native_dataset_id=snapshot.native_dataset_id,
            manifest_sha256=snapshot.manifest_sha256, repository_name=snapshot.repository_name,
            base_commit_sha=snapshot.base_commit_sha, case_count=len(snapshot.cases),
            source_key=snapshot.source_key, import_status="contract_validated")
        vid = (await self.session.execute(stmt.on_conflict_do_nothing(
            constraint="uq_eval_dataset_digest").returning(DatasetVersionRow.id))).scalar_one_or_none()
        created = vid is not None
        if created:
            await self.session.execute(insert(DatasetCaseRow), [
                dict(id=uuid4(), dataset_version_id=vid, case_id=c.case_id, split=c.split,
                     requirement=c.requirement, repository_name=c.repository_name,
                     base_commit_sha=c.base_commit_sha, input_digest=c.input_digest)
                for c in snapshot.cases
            ])
        else:
            version = (await self.session.scalars(select(DatasetVersionRow).where(
                DatasetVersionRow.dataset_id == dataset_id,
                DatasetVersionRow.manifest_sha256 == snapshot.manifest_sha256))).one()
            vid = version.id
            rows = (await self.session.execute(select(DatasetCaseRow.case_id, DatasetCaseRow.split,
                DatasetCaseRow.input_digest).where(DatasetCaseRow.dataset_version_id == vid))).all()
            if version.case_count != len(snapshot.cases) or set(map(tuple, rows)) != {
                (c.case_id, c.split, c.input_digest) for c in snapshot.cases
            }:
                raise AppError(409, "stored_version_conflict", "Existing immutable version differs from validated source")
        return dataset_id, vid, created

    async def list_datasets(self, limit, offset):
        count = select(func.count(DatasetVersionRow.id)).where(
            DatasetVersionRow.dataset_id == DatasetRow.id).correlate(DatasetRow).scalar_subquery()
        total = (await self.session.execute(select(func.count()).select_from(DatasetRow))).scalar_one()
        rows = (await self.session.execute(select(DatasetRow, count.label("version_count")).order_by(
            DatasetRow.dataset_key, DatasetRow.id).limit(limit).offset(offset))).all()
        return rows, total

    async def list_versions(self, dataset_id, limit, offset):
        if await self.session.get(DatasetRow, dataset_id) is None:
            raise AppError(404, "dataset_not_found", "Dataset not found")
        q = select(DatasetVersionRow).where(DatasetVersionRow.dataset_id == dataset_id)
        total = (await self.session.execute(select(func.count()).select_from(q.subquery()))).scalar_one()
        rows = (await self.session.scalars(q.order_by(DatasetVersionRow.imported_at.desc(),
            DatasetVersionRow.id).limit(limit).offset(offset))).all()
        return rows, total

    async def version(self, vid):
        v = await self.session.get(DatasetVersionRow, vid)
        if v is None:
            raise AppError(404, "version_not_found", "Dataset version not found")
        return v

    async def split_counts(self, vid):
        rows = (await self.session.execute(select(DatasetCaseRow.split, func.count()).where(
            DatasetCaseRow.dataset_version_id == vid).group_by(DatasetCaseRow.split))).all()
        return {**dict.fromkeys(("regression", "development", "holdout"), 0), **dict(rows)}

    async def list_cases(self, vid, split, limit, offset):
        await self.version(vid)
        q = select(DatasetCaseRow).where(DatasetCaseRow.dataset_version_id == vid)
        if split:
            q = q.where(DatasetCaseRow.split == split)
        total = (await self.session.execute(select(func.count()).select_from(q.subquery()))).scalar_one()
        rows = (await self.session.scalars(q.order_by(DatasetCaseRow.case_id).limit(limit).offset(offset))).all()
        return rows, total

    async def case(self, vid, cid):
        await self.version(vid)
        row = (await self.session.scalars(select(DatasetCaseRow).where(
            DatasetCaseRow.dataset_version_id == vid, DatasetCaseRow.case_id == cid))).one_or_none()
        if row is None:
            raise AppError(404, "case_not_found", "Case not found")
        return row
