from pathlib import Path
import numpy as np
from PIL import Image


class ImageEmbedder:
    """图片向量化，使用 CLIP 模型。"""

    def __init__(self, model_name: str = "ViT-B-32", pretrained: str = "openai"):
        self.model_name = model_name
        self.pretrained = pretrained
        self._model = None
        self._preprocess = None
        self._tokenizer = None

    def _load_model(self):
        if self._model is None:
            import open_clip
            self._model, _, self._preprocess = open_clip.create_model_and_transforms(
                self.model_name, pretrained=self.pretrained
            )
            self._tokenizer = open_clip.get_tokenizer(self.model_name)
        return self._model

    def embed_image(self, image_path: str | Path) -> np.ndarray:
        """将图片编码为向量。"""
        import torch
        self._load_model()
        img = Image.open(image_path).convert("RGB")
        img_tensor = self._preprocess(img).unsqueeze(0)
        with torch.no_grad():
            features = self._model.encode_image(img_tensor)
        features = features / features.norm(dim=-1, keepdim=True)
        return features.squeeze().numpy()

    def embed_text(self, text: str) -> np.ndarray:
        """用 CLIP 文本编码器编码文本，用于跨模态检索。"""
        import torch
        self._load_model()
        tokens = self._tokenizer([text])
        with torch.no_grad():
            features = self._model.encode_text(tokens)
        features = features / features.norm(dim=-1, keepdim=True)
        return features.squeeze().numpy()
