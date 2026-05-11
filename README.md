# Multi-Modal RAG

多模态检索增强生成系统，支持文本、图片、知识图谱三种模态的检索与融合。

## 项目结构

```
├── config/                 # 配置文件
├── text/                   # 文本模态
│   ├── preprocessing/      #   文本清洗、分块
│   ├── embedding/          #   文本向量化
│   └── retrieval/          #   文本检索
├── image/                  # 图片模态
│   ├── preprocessing/      #   图片预处理、OCR
│   ├── embedding/          #   图片向量化
│   └── retrieval/          #   图片检索
├── knowledge_graph/        # 知识图谱模态
│   ├── construction/       #   图谱构建
│   ├── preprocessing/      #   实体/关系抽取
│   └── retrieval/          #   图谱查询
├── fusion/                 # 多模态融合策略
├── retriever/              # 统一检索器
├── generator/              # 生成模块（LLM调用）
├── pipeline/               # 端到端流水线
└── utils/                  # 公共工具
```

## 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# 配置
# 编辑 config/config.yaml

# 运行
python -m pipeline.main --query "你的问题"
```
