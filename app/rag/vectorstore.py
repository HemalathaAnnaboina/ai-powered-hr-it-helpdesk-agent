"""ChromaDB vector store backed by Sentence Transformers embeddings."""

from __future__ import annotations

import hashlib
import logging
import math
import re
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

from app.config import get_settings
from app.rag.loader import PolicyChunk, load_policy_chunks

logger = logging.getLogger(__name__)


class SentenceTransformerEmbeddingFn(EmbeddingFunction[Documents]):
    """ChromaDB EmbeddingFunction powered by Sentence Transformers."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        try:
            self._model = SentenceTransformer(model_name, local_files_only=True)
        except Exception:
            self._model = SentenceTransformer(model_name)

    @staticmethod
    def name() -> str:
        return "sentence_transformer_custom"

    def get_config(self) -> dict[str, Any]:
        return {"model_name": self.model_name}

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "SentenceTransformerEmbeddingFn":
        return SentenceTransformerEmbeddingFn(model_name=config["model_name"])

    def __call__(self, input: Documents) -> Embeddings:
        vectors = self._model.encode(list(input), normalize_embeddings=True)
        return [vec.tolist() for vec in vectors]


class DeterministicHashEmbeddingFn(EmbeddingFunction[Documents]):
    """Offline fallback embedding function if HuggingFace weights cannot be fetched."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    @staticmethod
    def name() -> str:
        return "deterministic_hash_fallback"

    def get_config(self) -> dict[str, Any]:
        return {"dim": self.dim}

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "DeterministicHashEmbeddingFn":
        return DeterministicHashEmbeddingFn(dim=int(config.get("dim", 384)))

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        if not tokens:
            return vec
        features = list(tokens) + [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
        for feat in features:
            digest = hashlib.sha256(feat.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if (digest[4] % 2 == 0) else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def __call__(self, input: Documents) -> Embeddings:
        return [self._embed_one(doc) for doc in input]


def _corpus_fingerprint(chunks: list[PolicyChunk]) -> str:
    """Compute a stable fingerprint of all chunk IDs and content hashes."""
    if not chunks:
        return "empty"
    joined = "|".join(f"{c.chunk_id}:{c.content_hash}" for c in chunks)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]


class PolicyVectorStore:
    """Manages ChromaDB collection lifecycle, embedding, and similarity search."""

    def __init__(
        self,
        persist_dir: str | None = None,
        collection_name: str | None = None,
        embedding_model: str | None = None,
        policies_dir: str | None = None,
    ) -> None:
        settings = get_settings()
        self.persist_dir = Path(persist_dir or settings.chroma_persist_dir)
        self.collection_name = collection_name or settings.chroma_collection
        self.embedding_model_name = embedding_model or settings.embedding_model
        self.policies_dir = Path(policies_dir or settings.policies_dir)

        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_backend: str = ""
        self._embedding_fn = self._init_embedding_fn()
        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._corpus_fp: str = "unknown"
        self._collection = self._get_or_create_collection()

    def _init_embedding_fn(self) -> EmbeddingFunction[Documents]:
        try:
            fn = SentenceTransformerEmbeddingFn(self.embedding_model_name)
            self.embedding_backend = f"sentence-transformers/{self.embedding_model_name}"
            logger.info("Loaded SentenceTransformer embedding model: %s", self.embedding_model_name)
            return fn
        except Exception as exc:
            logger.warning(
                "Could not load SentenceTransformer '%s' (%s). Falling back to deterministic hash embeddings.",
                self.embedding_model_name,
                exc,
            )
            self.embedding_backend = "offline-hash-fallback"
            return DeterministicHashEmbeddingFn(dim=384)

    def _get_or_create_collection(self, corpus_fp: str | None = None) -> Any:
        metadata: dict[str, Any] = {
            "hnsw:space": "cosine",
            "embedding_backend": self.embedding_backend,
        }
        if corpus_fp is not None:
            metadata["corpus_fingerprint"] = corpus_fp
        return self._client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self._embedding_fn,
            metadata=metadata,
        )

    def _reset_collection(self, corpus_fp: str) -> None:
        try:
            self._client.delete_collection(self.collection_name)
        except Exception:
            pass
        self._collection = self._get_or_create_collection(corpus_fp=corpus_fp)

    def _refresh_collection_if_missing(self) -> int:
        """Recover transparently if another process recreated the ChromaDB collection on disk."""
        try:
            return self._collection.count()
        except Exception:
            self._collection = self._get_or_create_collection()
            return self._collection.count()

    def ensure_indexed(self, force_reindex: bool = False) -> int:
        """Index policy documents if collection is empty, stale, or `force_reindex` is True."""
        chunks: list[PolicyChunk] = load_policy_chunks(self.policies_dir)
        target_fp = _corpus_fingerprint(chunks)
        existing_count = self._refresh_collection_if_missing()
        meta = self._collection.metadata or {}

        if (
            not force_reindex
            and existing_count == len(chunks)
            and existing_count > 0
            and meta.get("embedding_backend") == self.embedding_backend
            and meta.get("corpus_fingerprint", target_fp) == target_fp
        ):
            # Upgrade legacy collection metadata without forced rebuild when compatible
            if "corpus_fingerprint" not in meta:
                self._collection.modify(
                    metadata={
                        "embedding_backend": self.embedding_backend,
                        "corpus_fingerprint": target_fp,
                    }
                )
            return existing_count

        if force_reindex or existing_count > 0:
            self._reset_collection(target_fp)
        else:
            self._collection.modify(
                metadata={
                    "embedding_backend": self.embedding_backend,
                    "corpus_fingerprint": target_fp,
                }
            )

        if not chunks:
            return 0

        self._collection.upsert(
            ids=[c.chunk_id for c in chunks],
            documents=[c.content for c in chunks],
            metadatas=[
                {
                    "document": c.document,
                    "document_title": c.document_title,
                    "document_id": c.document_id,
                    "category": c.category,
                    "section": c.section,
                    "section_index": c.section_index,
                    "chunk_index": c.chunk_index,
                    "content_hash": c.content_hash,
                }
                for c in chunks
            ],
        )
        logger.info("Indexed %d policy chunks into ChromaDB collection '%s'.", len(chunks), self.collection_name)
        return len(chunks)

    def count(self) -> int:
        """Return number of indexed chunks."""
        return self._refresh_collection_if_missing()

    def query(self, query_text: str, top_k: int = 4) -> list[dict[str, Any]]:
        """Query ChromaDB and return normalized chunk matches with relevance scores."""
        if not (query_text or "").strip():
            return []

        if self._refresh_collection_if_missing() == 0:
            self.ensure_indexed()

        total_count = self._refresh_collection_if_missing()
        if total_count == 0:
            return []

        n_results = min(max(1, top_k), total_count)
        try:
            raw = self._collection.query(
                query_texts=[query_text],
                n_results=n_results,
                include=["documents", "metadatas", "distances"],
            )
        except Exception:
            self._collection = self._get_or_create_collection()
            if self._collection.count() == 0:
                self.ensure_indexed()
            raw = self._collection.query(
                query_texts=[query_text],
                n_results=min(max(1, top_k), max(1, self._collection.count())),
                include=["documents", "metadatas", "distances"],
            )

        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        dists = (raw.get("distances") or [[]])[0]

        results: list[dict[str, Any]] = []
        for doc, meta, dist in zip(docs, metas, dists):
            score = max(0.0, min(1.0, 1.0 - float(dist)))
            results.append(
                {
                    "document": meta.get("document", "unknown"),
                    "document_title": meta.get("document_title", "Policy Document"),
                    "document_id": meta.get("document_id", ""),
                    "category": meta.get("category", "General"),
                    "section": meta.get("section", "General"),
                    "content_hash": meta.get("content_hash", ""),
                    "content": doc,
                    "relevance_score": round(score, 4),
                }
            )
        return results
