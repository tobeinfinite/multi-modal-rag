class GraphRetriever:
    """基于知识图谱的检索器，支持子图检索和路径查询。"""

    def __init__(self, uri: str, user: str, password: str, top_k: int = 5):
        self.uri = uri
        self.user = user
        self.password = password
        self.top_k = top_k
        self._driver = None

    def connect(self):
        from neo4j import GraphDatabase
        self._driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))

    def close(self):
        if self._driver:
            self._driver.close()

    def retrieve_by_entity(self, entity: str, hops: int = 2) -> list[dict]:
        """以实体为中心检索 n 跳子图。"""
        query = (
            f"MATCH path = (e:Entity {{name: $entity}})-[*1..{hops}]-(related) "
            "RETURN path LIMIT $limit"
        )
        with self._driver.session() as session:
            result = session.run(query, entity=entity, limit=self.top_k)
            subgraphs = []
            for record in result:
                path = record["path"]
                nodes = [{"name": n["name"]} for n in path.nodes]
                edges = [{"type": r.type, "start": r.start_node["name"], "end": r.end_node["name"]}
                         for r in path.relationships]
                subgraphs.append({"nodes": nodes, "edges": edges, "modality": "kg"})
            return subgraphs

    def retrieve_by_keywords(self, keywords: list[str]) -> list[dict]:
        """基于关键词匹配检索相关三元组。"""
        query = (
            "MATCH (h:Entity)-[r]->(t:Entity) "
            "WHERE any(kw IN $keywords WHERE h.name CONTAINS kw OR t.name CONTAINS kw) "
            "RETURN h.name AS head, type(r) AS relation, t.name AS tail "
            "LIMIT $limit"
        )
        with self._driver.session() as session:
            result = session.run(query, keywords=keywords, limit=self.top_k)
            return [{"head": r["head"], "relation": r["relation"], "tail": r["tail"],
                     "modality": "kg"} for r in result]
