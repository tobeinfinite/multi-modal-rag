import numpy as np
from typing import Optional

from text.embedding.text_embedder import TextEmbedder


class TextRetriever:
    """基于向量相似度的文本检索器。"""

    def __init__(self, embedder: TextEmbedder, top_k: int = 5):
        self.embedder = embedder
        self.top_k = top_k
        self._chunks: list[dict] = []
        self._vectors: Optional[np.ndarray] = None

    def index(self, chunks: list[dict]):
        """建立索引。chunks: [{"text": str, "metadata": dict}, ...]"""
        self._chunks = chunks
        texts = [c["text"] for c in chunks]
        self._vectors = self.embedder.embed(texts)

    def retrieve(self, query: str) -> list[dict]:
        """检索与 query 最相似的 top_k 个文本块。"""
        query_vec = self.embedder.embed_single(query)
        scores = self._vectors @ query_vec
        top_indices = np.argsort(scores)[-self.top_k:][::-1]
        results = []
        for i in top_indices:
            results.append({
                "text": self._chunks[i]["text"],
                "metadata": self._chunks[i]["metadata"],
                "score": float(scores[i]),
                "modality": "text",
            })
        return results
