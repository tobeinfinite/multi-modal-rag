import argparse
from pathlib import Path

from utils.config_loader import load_config
from text.preprocessing.text_splitter import TextSplitter
from text.embedding.text_embedder import TextEmbedder
from text.retrieval.text_retriever import TextRetriever
from image.embedding.image_embedder import ImageEmbedder
from image.retrieval.image_retriever import ImageRetriever
from knowledge_graph.retrieval.graph_retriever import GraphRetriever
from fusion.fusion_strategy import WeightedFusion
from retriever.unified_retriever import UnifiedRetriever
from generator.llm_generator import LLMGenerator


def build_pipeline(config: dict) -> tuple[UnifiedRetriever, LLMGenerator]:
    """根据配置构建端到端 RAG 流水线。"""
    # Text
    text_embedder = TextEmbedder(
        model_name=config["text"]["embedding_model"],
        backend="sentence-transformers",
    )
    text_retriever = TextRetriever(embedder=text_embedder, top_k=config["retrieval"]["top_k"])

    # Image
    image_embedder = ImageEmbedder(
        model_name=config["image"]["embedding_model"],
    )
    image_retriever = ImageRetriever(embedder=image_embedder, top_k=config["retrieval"]["top_k"])

    # KG（可选，需要 Neo4j 连接）
    kg_config = config["knowledge_graph"]
    graph_retriever = GraphRetriever(
        uri=kg_config["neo4j_uri"],
        user=kg_config["neo4j_user"],
        password=kg_config["neo4j_password"],
        top_k=config["retrieval"]["top_k"],
    )

    # Fusion
    fusion = WeightedFusion(weights={
        "text": config["fusion"]["text_weight"],
        "image": config["fusion"]["image_weight"],
        "kg": config["fusion"]["kg_weight"],
    })

    # Unified Retriever
    retriever = UnifiedRetriever(
        text_retriever=text_retriever,
        image_retriever=image_retriever,
        graph_retriever=graph_retriever,
        fusion=fusion,
    )

    # Generator
    generator = LLMGenerator(
        model=config["generation"]["model"],
        max_tokens=config["generation"]["max_tokens"],
        temperature=config["generation"]["temperature"],
    )

    return retriever, generator


def main():
    parser = argparse.ArgumentParser(description="多模态 RAG 系统")
    parser.add_argument("--query", type=str, required=True, help="用户查询")
    parser.add_argument("--config", type=str, default=None, help="配置文件路径")
    parser.add_argument("--modalities", nargs="+", default=["text", "image", "kg"],
                        help="启用的模态: text image kg")
    args = parser.parse_args()

    config = load_config(args.config)
    retriever, generator = build_pipeline(config)

    # 检索
    results = retriever.retrieve(args.query, modalities=args.modalities)
    print(f"检索到 {len(results)} 条结果")

    # 生成
    answer = generator.generate(args.query, results)
    print(f"\n回答：\n{answer}")


if __name__ == "__main__":
    main()
