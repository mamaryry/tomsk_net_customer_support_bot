"""
RAG (Retrieval-Augmented Generation) по базе знаний компании.

Зачем это здесь:
  1. Бот отвечает только из доверенной БЗ -> меньше галлюцинаций.
  2. Порог релевантности служит retrieval-rail: если в БЗ нет релевантного
     контекста, бот честно говорит, что не знает, и предлагает поддержку.

Реализация на FAISS + multilingual-e5. Есть мягкий фолбэк на TF-IDF,
если sentence-transformers/faiss недоступны (чтобы тесты шли и на голом CPU).
"""
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

from config import CONFIG


@dataclass
class RetrievedChunk:
    text: str
    score: float


def _split_into_chunks(text: str, size: int, overlap: int) -> List[str]:
    """Чанкинг по абзацам с учётом заголовков markdown и перекрытия."""
    # Разбиваем по разделам (заголовки ## / ###), сохраняя заголовок в чанке.
    sections = re.split(r"\n(?=#{2,3}\s)", text)
    chunks: List[str] = []
    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue
        if len(sec) <= size:
            chunks.append(sec)
            continue
        # Длинный раздел дополнительно режем с перекрытием.
        start = 0
        while start < len(sec):
            chunks.append(sec[start:start + size])
            start += size - overlap
    return chunks


class KnowledgeBase:
    """Векторное хранилище поверх базы знаний с поиском по близости."""

    def __init__(self, cfg=CONFIG.rag):
        self.cfg = cfg
        self.chunks: List[str] = []
        self._backend = None       # "st" (sentence-transformers) | "tfidf"
        self._embedder = None
        self._index = None
        self._tfidf = None
        self._matrix = None
        self._build()

    def _load_text(self) -> str:
        path = Path(self.cfg.knowledge_base_path)
        return path.read_text(encoding="utf-8")

    def _build(self) -> None:
        text = self._load_text()
        self.chunks = _split_into_chunks(
            text, self.cfg.chunk_size, self.cfg.chunk_overlap
        )
        try:
            self._build_st_backend()
            self._backend = "st"
        except Exception as exc:  # noqa: BLE001
            from logger import console
            console.warning(f"sentence-transformers/FAISS недоступны ({exc}). "
                            f"Фолбэк на TF-IDF.")
            self._build_tfidf_backend()
            self._backend = "tfidf"

    # ---- backend: sentence-transformers + FAISS ----
    def _build_st_backend(self) -> None:
        import faiss  # noqa: F401
        import numpy as np
        from sentence_transformers import SentenceTransformer

        self._embedder = SentenceTransformer(self.cfg.embedding_model)
        # e5 требует префикс "passage: " для документов.
        passages = [f"passage: {c}" for c in self.chunks]
        emb = self._embedder.encode(passages, normalize_embeddings=True,
                                    convert_to_numpy=True)
        import faiss
        self._index = faiss.IndexFlatIP(emb.shape[1])  # IP по нормированным = cos
        self._index.add(emb.astype(np.float32))

    # ---- backend: TF-IDF (фолбэк) ----
    def _build_tfidf_backend(self) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer
        self._tfidf = TfidfVectorizer()
        self._matrix = self._tfidf.fit_transform(self.chunks)

    def retrieve(self, query: str) -> List[RetrievedChunk]:
        k = self.cfg.top_k_retrieval
        if self._backend == "st":
            import numpy as np
            q = self._embedder.encode([f"query: {query}"],
                                      normalize_embeddings=True,
                                      convert_to_numpy=True).astype(np.float32)
            scores, idx = self._index.search(q, k)
            return [RetrievedChunk(self.chunks[i], float(s))
                    for s, i in zip(scores[0], idx[0]) if i != -1]
        else:
            from sklearn.metrics.pairwise import cosine_similarity
            qv = self._tfidf.transform([query])
            sims = cosine_similarity(qv, self._matrix)[0]
            top = sims.argsort()[::-1][:k]
            return [RetrievedChunk(self.chunks[i], float(sims[i])) for i in top]

    def has_relevant_context(self, query: str) -> Tuple[bool, List[RetrievedChunk]]:
        """Retrieval-rail: есть ли в БЗ контекст выше порога релевантности."""
        chunks = self.retrieve(query)
        if not chunks:
            return False, []
        threshold = (self.cfg.min_relevance_score if self._backend == "st"
                     else self.cfg.min_relevance_score_tfidf)
        relevant = chunks[0].score >= threshold
        return relevant, chunks

    def build_context(self, chunks: List[RetrievedChunk]) -> str:
        return "\n\n---\n\n".join(c.text for c in chunks)
