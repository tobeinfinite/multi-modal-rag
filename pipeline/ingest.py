"""数据摄取脚本：将文本、图片、知识图谱数据导入系统。"""
from pathlib import Path

from utils.config_loader import load_config
from text.preprocessing.text_splitter import TextSplitter
from text.embedding.text_embedder import TextEmbedder
from text.retrieval.text_retriever import TextRetriever
from image.preprocessing.image_processor import ImageProcessor
from image.embedding.image_embedder import ImageEmbedder
from image.retrieval.image_retriever import ImageRetriever
from knowledge_graph.construction.graph_builder import GraphBuilder
from knowledge_graph.preprocessing.entity_extractor import EntityExtractor


def ingest_text(directory: str | Path, config: dict) -> TextRetriever:
    """从目录中读取文本文件，构建检索索引。"""
    directory = Path(directory)
    splitter = TextSplitter(
        chunk_size=config["text"]["chunk_size"],
        chunk_overlap=config["text"]["chunk_overlap"],
    )
    embedder = TextEmbedder(model_name=config["text"]["embedding_model"])
    retriever = TextRetriever(embedder=embedder, top_k=config["retrieval"]["top_k"])

    documents = []
    for f in directory.glob("**/*.txt"):
        text = f.read_text(encoding="utf-8")
        documents.append({"text": text, "metadata": {"source": str(f)}})

    chunks = splitter.split_documents(documents)
    retriever.index(chunks)
    print(f"文本索引完成：{len(documents)} 文档 → {len(chunks)} 块")
    return retriever


def ingest_images(directory: str | Path, config: dict) -> ImageRetriever:
    """从目录中读取图片，构建检索索引。"""
    directory = Path(directory)
    processor = ImageProcessor(max_size=config["image"]["max_image_size"])
    embedder = ImageEmbedder(model_name=config["image"]["embedding_model"])
    retriever = ImageRetriever(embedder=embedder, top_k=config["retrieval"]["top_k"])

    items = []
    for f in directory.glob("**/*"):
        if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
            caption = processor.extract_text(f) or f.stem
            items.append({"path": str(f), "caption": caption, "metadata": {"source": str(f)}})

    retriever.index(items)
    print(f"图片索引完成：{len(items)} 张图片")
    return retriever


def ingest_kg(directory: str | Path, config: dict) -> GraphBuilder:
    """从文本中抽取三元组，构建知识图谱。"""
    directory = Path(directory)
    kg_config = config["knowledge_graph"]
    builder = GraphBuilder(
        uri=kg_config["neo4j_uri"],
        user=kg_config["neo4j_user"],
        password=kg_config["neo4j_password"],
    )
    builder.connect()
    extractor = EntityExtractor(ner_model=kg_config["ner_model"])

    total = 0
    for f in directory.glob("**/*.txt"):
        text = f.read_text(encoding="utf-8")
        triplets = extractor.extract_triplets(text)
        builder.add_triplets(triplets)
        total += len(triplets)

    print(f"知识图谱构建完成：{total} 个三元组")
    return builder
