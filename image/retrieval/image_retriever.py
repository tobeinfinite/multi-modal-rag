import numpy as np
from typing import Optional

from image.embedding.image_embedder import ImageEmbedder


class ImageRetriever:
    """基于 CLIP 向量的图片检索器，支持文本查询检索图片。"""

    def __init__(self, embedder: ImageEmbedder, top_k: int = 5):
        self.embedder = embedder
        self.top_k = top_k
        self._items: list[dict] = []
        self._vectors: Optional[np.ndarray] = None

    def index(self, items: list[dict]):
        """建立图片索引。items: [{"path": str, "caption": str, "metadata": dict}, ...]"""
        self._items = items
        vectors = [self.embedder.embed_image(item["path"]) for item in items]
        self._vectors = np.stack(vectors)

    def retrieve(self, query: str) -> list[dict]:
        """用文本查询检索最相关的图片。"""
        query_vec = self.embedder.embed_text(query)
        scores = self._vectors @ query_vec
        top_indices = np.argsort(scores)[-self.top_k:][::-1]
        results = []
        for i in top_indices:
            results.append({
                "path": self._items[i]["path"],
                "caption": self._items[i].get("caption", ""),
                "metadata": self._items[i].get("metadata", {}),
                "score": float(scores[i]),
                "modality": "image",
            })
        return results
