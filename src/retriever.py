"""Hybrid retriever: ChromaDB vector search + BM25 merged via RRF + CrossEncoder reranking."""

from pathlib import Path
import re

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from src.ingest import DocumentChunk

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHROMA_DIR = PROJECT_ROOT / "data" / "chroma"
COLLECTION_NAME = "rag_documents"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer for BM25."""
    return re.findall(r"[a-z0-9]+", text.lower())


class HybridRetriever:
    """Combines ChromaDB dense retrieval and BM25 sparse retrieval with RRF and reranking."""

    def __init__(
        self,
        chroma_dir: Path = CHROMA_DIR,
        embed_model_name: str = EMBED_MODEL_NAME,
        rerank_model_name: str = RERANK_MODEL_NAME,
    ) -> None:
        self.chroma_dir = chroma_dir
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.chroma_dir))
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        self.embedder = SentenceTransformer(embed_model_name)
        self.reranker = CrossEncoder(rerank_model_name)

        self._bm25: BM25Okapi | None = None
        self._chunk_ids: list[str] = []
        self._chunk_store: dict[str, dict] = {}
        self.load_from_chroma()

    def load_from_chroma(self) -> int:
        """Load existing chunks from ChromaDB into the in-memory BM25 index."""
        data = self.collection.get(include=["documents", "metadatas"])
        ids = data.get("ids") or []
        docs = data.get("documents") or []
        metas = data.get("metadatas") or []

        self._chunk_ids = []
        self._chunk_store = {}
        tokenized_corpus: list[list[str]] = []

        for cid, doc, meta in zip(ids, docs, metas):
            if not doc:
                continue
            self._chunk_ids.append(cid)
            self._chunk_store[cid] = {
                "chunk_id": cid,
                "text": doc,
                "source": (meta or {}).get("source", "unknown"),
                "page": int((meta or {}).get("page", 1)),
            }
            tokenized_corpus.append(_tokenize(doc))

        self._bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None
        return len(self._chunk_ids)

    def clear(self) -> None:
        """Delete all indexed documents from ChromaDB and reset BM25."""
        self.client.delete_collection(COLLECTION_NAME)
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        self._bm25 = None
        self._chunk_ids = []
        self._chunk_store = {}

    def list_sources(self) -> list[str]:
        """Return sorted unique source filenames currently indexed."""
        return sorted({item["source"] for item in self._chunk_store.values()})

    def index_chunks(self, chunks: list[DocumentChunk], reset: bool = False) -> int:
        """Embed and store chunks in ChromaDB, then refresh the BM25 index."""
        if reset:
            self.clear()
        if not chunks:
            return 0

        texts = [c.text for c in chunks]
        embeddings = self.embedder.encode(texts, show_progress_bar=False).tolist()
        ids = [c.chunk_id for c in chunks]
        metadatas = [
            {"source": c.source, "page": c.page, "chunk_index": c.chunk_index}
            for c in chunks
        ]

        self.collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return self.load_from_chroma()

    def search(
        self,
        query: str,
        top_k_vector: int = 15,
        top_k_bm25: int = 15,
        rrf_k: int = 60,
        rerank_candidates: int = 15,
        final_top_k: int = 5,
    ) -> list[dict]:
        """Run vector + BM25 search, merge with RRF, and rerank with a cross-encoder."""
        if not self._chunk_ids or not query.strip():
            return []

        rrf_scores: dict[str, float] = {}

        # 1. Dense vector search via ChromaDB
        n_vec = min(top_k_vector, len(self._chunk_ids))
        query_emb = self.embedder.encode([query], show_progress_bar=False).tolist()
        vec_res = self.collection.query(query_embeddings=query_emb, n_results=n_vec)
        vec_ids = (vec_res.get("ids") or [[]])[0]
        for rank, cid in enumerate(vec_ids, start=1):
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)

        # 2. Sparse BM25 search
        if self._bm25 is not None:
            q_tokens = _tokenize(query)
            if q_tokens:
                bm25_scores = self._bm25.get_scores(q_tokens)
                top_bm25_indices = sorted(
                    range(len(bm25_scores)),
                    key=lambda i: bm25_scores[i],
                    reverse=True,
                )[:top_k_bm25]
                for rank, idx in enumerate(top_bm25_indices, start=1):
                    if bm25_scores[idx] > 0:
                        cid = self._chunk_ids[idx]
                        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)

        if not rrf_scores:
            return []

        # 3. Take top RRF candidates and rerank with CrossEncoder
        candidate_ids = sorted(
            rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True
        )[:rerank_candidates]
        candidates = [self._chunk_store[cid] for cid in candidate_ids if cid in self._chunk_store]
        if not candidates:
            return []

        pairs = [(query, c["text"]) for c in candidates]
        ce_scores = self.reranker.predict(pairs)

        ranked = sorted(
            zip(candidates, ce_scores),
            key=lambda item: float(item[1]),
            reverse=True,
        )[:final_top_k]

        return [
            {
                "chunk_id": item["chunk_id"],
                "text": item["text"],
                "source": item["source"],
                "page": item["page"],
                "score": float(score),
            }
            for item, score in ranked
        ]
