from text.retrieval.text_retriever import TextRetriever
from image.retrieval.image_retriever import ImageRetriever
from knowledge_graph.retrieval.graph_retriever import GraphRetriever
from fusion.fusion_strategy import FusionStrategy, WeightedFusion


class UnifiedRetriever:
    """统一检索器：协调文本、图片、知识图谱的检索与融合。"""

    def __init__(
        self,
        text_retriever: TextRetriever | None = None,
        image_retriever: ImageRetriever | None = None,
        graph_retriever: GraphRetriever | None = None,
        fusion: FusionStrategy | None = None,
    ):
        self.text_retriever = text_retriever
        self.image_retriever = image_retriever
        self.graph_retriever = graph_retriever
        self.fusion = fusion or WeightedFusion()

    def retrieve(self, query: str, modalities: list[str] | None = None) -> list[dict]:
        """多模态统一检索。modalities 控制启用哪些模态。"""
        if modalities is None:
            modalities = ["text", "image", "kg"]

        results = {}

        if "text" in modalities and self.text_retriever:
            results["text"] = self.text_retriever.retrieve(query)

        if "image" in modalities and self.image_retriever:
            results["image"] = self.image_retriever.retrieve(query)

        if "kg" in modalities and self.graph_retriever:
            # 用 query 的关键词做图谱检索（简化）
            keywords = query.split()
            results["kg"] = self.graph_retriever.retrieve_by_keywords(keywords)

        return self.fusion.fuse(results)
