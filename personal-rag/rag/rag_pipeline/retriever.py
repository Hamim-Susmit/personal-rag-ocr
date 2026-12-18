from __future__ import annotations

from rag.rag_pipeline.hybrid import bm25, reciprocal_rank_fusion
from rag.core.models import RetrievedChunk
from rag.embeddings.embedder import Embedder
from rag.store.metadata_store import MetadataStore
from rag.store.vector_store import VectorStore


class Retriever:
    def __init__(self, embedder: Embedder, vector_store: VectorStore, metadata_store: MetadataStore) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.metadata_store = metadata_store

    def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        query_embedding = self.embedder.embed([query])
        matches = self.vector_store.search(query_embedding, top_k)
        ids = [chunk_id for chunk_id, _ in matches]
        chunks = self.metadata_store.get_chunks_by_ids(ids)
        score_map = {chunk_id: score for chunk_id, score in matches}
        for chunk in chunks:
            chunk.score = score_map.get(chunk.chunk_id, 0.0)
        return chunks

    def retrieve_hybrid(self, query: str, top_k: int) -> list[RetrievedChunk]:
        if top_k <= 0 or not query.strip():
            return []
        candidates = max(top_k * 4, 20)
        semantic = self.retrieve(query, candidates)
        documents = {row["chunk_id"]: row["text"] for row in self.metadata_store.all_chunks()}
        lexical = bm25(query, documents)[:candidates]
        ranked = reciprocal_rank_fusion([c.chunk_id for c in semantic], lexical)[:top_k]
        scores = dict(ranked)
        chunks = self.metadata_store.get_chunks_by_ids(list(scores))
        for chunk in chunks:
            chunk.score = scores[chunk.chunk_id]
        return chunks
