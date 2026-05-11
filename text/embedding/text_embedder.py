import numpy as np


class TextEmbedder:
    """文本向量化，支持 sentence-transformers 或 OpenAI embedding。"""

    def __init__(self, model_name: str = "text-embedding-3-small", backend: str = "openai"):
        self.model_name = model_name
        self.backend = backend
        self._model = None

    def _load_model(self):
        if self._model is None:
            if self.backend == "sentence-transformers":
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name)
            # openai backend 不需要预加载
        return self._model

    def embed(self, texts: list[str]) -> np.ndarray:
        """将文本列表编码为向量矩阵。"""
        if self.backend == "sentence-transformers":
            model = self._load_model()
            return model.encode(texts, normalize_embeddings=True)
        elif self.backend == "openai":
            from openai import OpenAI
            client = OpenAI()
            resp = client.embeddings.create(input=texts, model=self.model_name)
            return np.array([d.embedding for d in resp.data])
        else:
            raise ValueError(f"Unknown backend: {self.backend}")

    def embed_single(self, text: str) -> np.ndarray:
        return self.embed([text])[0]
