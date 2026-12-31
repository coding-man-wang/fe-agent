import asyncio
from sqlalchemy.ext.asyncio import AsyncSession
from .adapter import load_snapshot
from .config import Settings
from .repository import DatasetRepository
from .schemas import ImportRequest, ImportView

class DatasetService:
    def __init__(self, settings: Settings, session: AsyncSession, import_slots: asyncio.Semaphore):
        self.settings, self.session, self.import_slots = settings, session, import_slots

    async def import_dataset(self, request: ImportRequest) -> ImportView:
        # Do not hold a database transaction during blocking disk parsing.
        async with self.import_slots:
            snapshot = await asyncio.to_thread(load_snapshot, self.settings, request.source_key,
                                              request.expected_manifest_sha256)
            async with self.session.begin():
                dataset_id, vid, created = await DatasetRepository(self.session).insert_snapshot(snapshot)
        return ImportView(dataset_id=dataset_id, version_id=vid,
                          manifest_sha256=snapshot.manifest_sha256, case_count=len(snapshot.cases),
                          created=created)
