class EntityExtractor:
    """从文本中抽取实体和关系，构建三元组。"""

    def __init__(self, ner_model: str = "bert-base-chinese", re_model: str = "rebel-large"):
        self.ner_model = ner_model
        self.re_model = re_model
        self._ner_pipeline = None
        self._re_pipeline = None

    def _load_ner(self):
        if self._ner_pipeline is None:
            from transformers import pipeline
            self._ner_pipeline = pipeline("ner", model=self.ner_model, aggregation_strategy="simple")
        return self._ner_pipeline

    def extract_entities(self, text: str) -> list[dict]:
        """抽取命名实体。返回 [{"text": str, "label": str, "start": int, "end": int}, ...]"""
        ner = self._load_ner()
        results = ner(text)
        return [{"text": r["word"], "label": r["entity_group"],
                 "start": r["start"], "end": r["end"]} for r in results]

    def extract_triplets(self, text: str) -> list[dict]:
        """用 REBEL 等模型从文本中抽取 (head, relation, tail) 三元组。"""
        from transformers import pipeline
        if self._re_pipeline is None:
            self._re_pipeline = pipeline("text2text-generation", model=self.re_model)
        output = self._re_pipeline(text)[0]["generated_text"]
        # REBEL 输出格式解析（简化版，实际需要更复杂的解析）
        triplets = []
        for part in output.split("<triplet>"):
            if "<subj>" in part and "<obj>" in part:
                head = part.split("<subj>")[0].strip()
                rel = part.split("<subj>")[1].split("<obj>")[0].strip()
                tail = part.split("<obj>")[1].strip()
                if head and rel and tail:
                    triplets.append({"head": head, "relation": rel, "tail": tail})
        return triplets
