"""Graph Store Manager using Neo4j"""
from langchain_community.graphs import Neo4jGraph

class GraphStoreManager:
    def __init__(self, neo4j_url, neo4j_user, neo4j_password):
        self.graph = Neo4jGraph(
            url=neo4j_url,
            username=neo4j_user,
            password=neo4j_password
        )
    
    def ingest_documents(self, documents, keyword_extractor):
        """Ingest documents into graph"""
        pass
    
    def retrieve(self, query, llm):
        """Retrieve via graph traversal"""
        pass
