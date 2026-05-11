class GraphBuilder:
    """知识图谱构建器，将三元组写入图数据库。"""

    def __init__(self, uri: str, user: str, password: str):
        self.uri = uri
        self.user = user
        self.password = password
        self._driver = None

    def connect(self):
        from neo4j import GraphDatabase
        self._driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))

    def close(self):
        if self._driver:
            self._driver.close()

    def add_triplet(self, head: str, relation: str, tail: str, properties: dict | None = None):
        """向图谱添加一个三元组。"""
        props = properties or {}
        query = (
            "MERGE (h:Entity {name: $head}) "
            "MERGE (t:Entity {name: $tail}) "
            f"MERGE (h)-[r:{relation}]->(t) "
            "SET r += $props"
        )
        with self._driver.session() as session:
            session.run(query, head=head, tail=tail, props=props)

    def add_triplets(self, triplets: list[dict]):
        """批量添加三元组。triplets: [{"head": str, "relation": str, "tail": str}, ...]"""
        for t in triplets:
            self.add_triplet(t["head"], t["relation"], t.get("tail", ""), t.get("properties"))
