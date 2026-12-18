"""Chunk indexing and retrieval for the RAG workspace."""

import asyncio
import logging

from .config import Settings
from .db import Store
from .lexical_index import read_lexical
from .semantic import AsyncEmbeddingClient, EmbeddingError, hybrid_retrieve
from .text_vectors import TextVectorIndex

logger = logging.getLogger(__name__)


class TextRetrieval:
    def __init__(self, store: Store, settings: Settings):
        self.store = store
        self.settings = settings
        self.text_vectors = TextVectorIndex(store)
        self.embedding = (
            AsyncEmbeddingClient(
                settings.embedding_base_url,
                settings.embedding_model,
                settings.embedding_api_key.get_secret_value(),
            )
            if settings.embedding_base_url and settings.embedding_model
            else None
        )

    async def index_document_text(self, project_id, document_id):
        if self.embedding is None:
            return
        chunks = await asyncio.to_thread(self.store.document_chunks, project_id, document_id)
        try:
            await self.text_vectors.ensure(project_id, chunks, self.embedding)
        except EmbeddingError as exc:
            # The document is already durable. A later semantic query can retry the missing batches.
            logger.warning("资料向量暂未完成入库：%s", exc)

    async def retrieve(self, project_id, query, limit=8):
        chunks, snapshot = await asyncio.to_thread(read_lexical, self.store, project_id, query)
        return await hybrid_retrieve(
            query,
            chunks,
            self.embedding,
            limit=limit,
            cache_dir=self.settings.data_dir / "embedding_cache",
            ranker_path=(self.settings.ranker_path or None) if self.embedding is None else None,
            snapshot=snapshot,
            vector_index=self.text_vectors,
            project_id=project_id,
        )
