from abc import ABC, abstractmethod


class FusionStrategy(ABC):
    """多模态检索结果融合策略基类。"""

    @abstractmethod
    def fuse(self, results: dict[str, list[dict]]) -> list[dict]:
        """
        融合多模态检索结果。
        results: {"text": [...], "image": [...], "kg": [...]}
        返回按相关性排序的统一结果列表。
        """
        ...


class WeightedFusion(FusionStrategy):
    """加权融合：根据模态权重重新打分后归并。"""

    def __init__(self, weights: dict[str, float] | None = None):
        self.weights = weights or {"text": 0.4, "image": 0.3, "kg": 0.3}

    def fuse(self, results: dict[str, list[dict]]) -> list[dict]:
        fused = []
        for modality, items in results.items():
            w = self.weights.get(modality, 0.0)
            for item in items:
                item["weighted_score"] = item.get("score", 0.0) * w
                fused.append(item)
        fused.sort(key=lambda x: x["weighted_score"], reverse=True)
        return fused


class ConcatFusion(FusionStrategy):
    """拼接融合：按模态依次拼接，不做重排。"""

    def __init__(self, order: list[str] | None = None):
        self.order = order or ["text", "image", "kg"]

    def fuse(self, results: dict[str, list[dict]]) -> list[dict]:
        fused = []
        for modality in self.order:
            fused.extend(results.get(modality, []))
        return fused
