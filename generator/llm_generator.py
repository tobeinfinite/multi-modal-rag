class LLMGenerator:
    """生成模块：基于检索结果和用户查询生成最终回答。"""

    def __init__(self, model: str = "gpt-4o", max_tokens: int = 2048, temperature: float = 0.7):
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature

    def _build_context(self, retrieved: list[dict]) -> str:
        """将多模态检索结果组装为上下文字符串。"""
        parts = []
        for i, item in enumerate(retrieved):
            modality = item.get("modality", "unknown")
            if modality == "text":
                parts.append(f"[文本{i+1}] {item['text']}")
            elif modality == "image":
                parts.append(f"[图片{i+1}] {item.get('caption', item.get('path', ''))}")
            elif modality == "kg":
                parts.append(f"[知识图谱{i+1}] {item.get('head', '')} --{item.get('relation', '')}--> {item.get('tail', '')}")
        return "\n".join(parts)

    def generate(self, query: str, retrieved: list[dict]) -> str:
        """根据检索结果生成回答。"""
        from openai import OpenAI
        client = OpenAI()

        context = self._build_context(retrieved)
        prompt = (
            f"根据以下多模态检索结果回答用户问题。如果检索结果不足以回答，请说明。\n\n"
            f"检索结果：\n{context}\n\n"
            f"用户问题：{query}\n\n"
            f"回答："
        )

        response = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        return response.choices[0].message.content
