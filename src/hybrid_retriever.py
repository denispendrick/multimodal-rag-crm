"""Hybrid Retriever combining vector and graph search"""

class HybridRetriever:
    def __init__(self, vector_manager, graph_manager):
        self.vector_manager = vector_manager
        self.graph_manager = graph_manager
    
    def retrieve(self, query, llm, k=5):
        """Perform hybrid retrieval"""
        vector_results = self.vector_manager.retrieve(query, k=k)
        graph_results = self.graph_manager.retrieve(query, llm)
        
        return {
            "vector_results": vector_results,
            "graph_results": graph_results
        }
