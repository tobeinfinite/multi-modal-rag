
class TextSplitter:
    """将长文本切分为适合嵌入的块。"""

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 64):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split(self, text: str) -> list[str]:
        """按字符切分文本，保留重叠区域。"""
        chunks = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            chunks.append(text[start:end])
            start += self.chunk_size - self.chunk_overlap
        return chunks

    def split_documents(self, documents: list[dict]) -> list[dict]:
        """批量切分文档，每个文档为 {"text": str, "metadata": dict}。"""
        results = []
        for doc in documents:
            for chunk in self.split(doc["text"]):
                results.append({"text": chunk, "metadata": doc.get("metadata", {})})
        return results
