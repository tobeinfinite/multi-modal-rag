from pathlib import Path
from PIL import Image


class ImageProcessor:
    """图片预处理：缩放、标准化、OCR 文本提取。"""

    def __init__(self, max_size: int = 1024, ocr_engine: str = "easyocr"):
        self.max_size = max_size
        self.ocr_engine = ocr_engine
        self._ocr_reader = None

    def preprocess(self, image_path: str | Path) -> Image.Image:
        """读取并标准化图片。"""
        img = Image.open(image_path).convert("RGB")
        if max(img.size) > self.max_size:
            ratio = self.max_size / max(img.size)
            new_size = (int(img.width * ratio), int(img.height * ratio))
            img = img.resize(new_size, Image.LANCZOS)
        return img

    def extract_text(self, image_path: str | Path) -> str:
        """OCR 提取图片中的文字。"""
        if self._ocr_reader is None:
            import easyocr
            self._ocr_reader = easyocr.Reader(["ch_sim", "en"])
        results = self._ocr_reader.readtext(str(image_path))
        return " ".join([r[1] for r in results])
