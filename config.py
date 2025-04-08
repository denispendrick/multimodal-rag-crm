"""Configuration management for RAG system"""

class RAGConfig:
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    TOP_K = 5
    NEO4J_URL = "bolt://localhost:7687"
    EMBEDDING_MODEL = "text-embedding-3-small"
    LLM_MODEL = "gpt-4o"
