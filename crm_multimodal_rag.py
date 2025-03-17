"""
Multi-Modal RAG System for CRM Industry
A comprehensive implementation combining vector search, graph databases, and hybrid retrieval
"""

import os
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

# Import from our modules
from src.vector_store import VectorStoreManager
from src.keyword_extractor import KeywordExtractor
from src.graph_store import GraphStoreManager
from src.hybrid_retriever import HybridRetriever
from config import RAGConfig

# LangChain imports
from langchain_openai import ChatOpenAI
from langchain.schema import Document


@dataclass
class CRMDocument:
    """Represents a CRM-related document"""
    content: str
    metadata: Dict[str, Any]
    doc_type: str  # 'customer_interaction', 'sales_data', 'support_ticket', etc.


class MultiModalRAGPipeline:
    """Complete multi-modal RAG pipeline for CRM"""
    
    def __init__(
        self,
        openai_api_key: str,
        neo4j_url: Optional[str] = None,
        neo4j_user: Optional[str] = None,
        neo4j_password: Optional[str] = None,
        config: Optional[RAGConfig] = None
    ):
        """
        Initialize Multi-Modal RAG Pipeline
        
        Args:
            openai_api_key: OpenAI API key
            neo4j_url: Neo4j connection URL (optional)
            neo4j_user: Neo4j username (optional)
            neo4j_password: Neo4j password (optional)
            config: RAGConfig instance (optional)
        """
        os.environ["OPENAI_API_KEY"] = openai_api_key
        
        # Use provided config or create default
        self.config = config or RAGConfig()
        
        # Initialize LLM
        self.llm = ChatOpenAI(
            model=self.config.llm.model,
            temperature=self.config.llm.temperature
        )
        
        # Initialize keyword extractor
        self.keyword_extractor = KeywordExtractor(self.llm)
        
        # Initialize vector store manager
        self.vector_manager = VectorStoreManager(
            embedding_model=self.config.vector_store.embedding_model,
            chunk_size=self.config.vector_store.chunk_size,
            chunk_overlap=self.config.vector_store.chunk_overlap,
            collection_name=self.config.vector_store.collection_name
        )
        
        # Initialize graph manager if credentials provided
        self.graph_manager = None
        if neo4j_url and neo4j_user and neo4j_password:
            try:
                self.graph_manager = GraphStoreManager(neo4j_url, neo4j_user, neo4j_password)
                self.hybrid_retriever = HybridRetriever(self.vector_manager, self.graph_manager)
                print("✓ Graph database enabled")
            except Exception as e:
                print(f"⚠ Graph database not available: {e}")
                print("  Continuing with vector-only mode")
        else:
            print("ℹ Running in vector-only mode (Neo4j not configured)")
        
        self.documents_ingested = False
    
    def ingest(self, documents: List[CRMDocument]) -> None:
        """
        Ingest documents into all stores
        
        Args:
            documents: List of CRMDocument objects
        """
        print(f"\n{'='*60}")
        print("Starting document ingestion...")
        print(f"{'='*60}\n")
        
        # Convert CRMDocument to dict format for processing
        doc_dicts = []
        for doc in documents:
            doc_dicts.append({
                'content': doc.content,
                'metadata': {**doc.metadata, 'doc_type': doc.doc_type}
            })
        
        # Extract keywords for all documents
        print("Extracting keywords...")
        for doc_dict in doc_dicts:
            keywords = self.keyword_extractor.extract_keywords(doc_dict['content'])
            doc_dict['metadata']['keywords'] = keywords
        
        # Ingest into vector store
        print("Ingesting into vector store...")
        self.vector_manager.ingest_documents(doc_dicts)
        
        # Ingest into graph store if available
        if self.graph_manager:
            print("Ingesting into graph store...")
            self.graph_manager.ingest_documents(doc_dicts, self.keyword_extractor)
        
        self.documents_ingested = True
        print(f"\n{'='*60}")
        print("✓ Ingestion complete!")
        print(f"{'='*60}\n")
    
    def generate_response(
        self,
        query: str,
        use_vector: bool = True,
        use_graph: bool = True,
        use_hybrid: bool = True
    ) -> Dict[str, Any]:
        """
        Generate response using multi-modal RAG
        
        Args:
            query: User query
            use_vector: Whether to use vector search
            use_graph: Whether to use graph search
            use_hybrid: Whether to use hybrid retrieval
        
        Returns:
            Dictionary with contexts and final answer
        """
        
        if not self.documents_ingested:
            return {"error": "No documents ingested yet. Please call ingest() first."}
        
        results = {
            "query": query,
            "vector_context": None,
            "graph_context": None,
            "hybrid_context": None,
            "final_answer": None
        }
        
        print(f"\n{'='*60}")
        print(f"Processing query: {query}")
        print(f"{'='*60}\n")
        
        # 1. Retrieve from vector store
        if use_vector:
            print("Retrieving from vector store...")
            vector_docs = self.vector_manager.retrieve(
                query, 
                k=self.config.retrieval.top_k
            )
            results["vector_context"] = "\n\n".join([doc.page_content for doc in vector_docs])
            print(f"✓ Found {len(vector_docs)} vector results")
        
        # 2. Retrieve from graph store
        if use_graph and self.graph_manager:
            print("Retrieving from graph store...")
            try:
                graph_context = self.graph_manager.retrieve(query, self.llm)
                results["graph_context"] = graph_context
                print(f"✓ Got graph results")
            except Exception as e:
                results["graph_context"] = f"Graph retrieval unavailable: {e}"
                print(f"⚠ Graph retrieval error: {e}")
        
        # 3. Hybrid retrieval
        if use_hybrid and self.graph_manager and self.hybrid_retriever:
            print("Performing hybrid retrieval...")
            hybrid_results = self.hybrid_retriever.retrieve(query, self.llm)
            results["hybrid_context"] = hybrid_results
            print(f"✓ Hybrid retrieval complete")
        
        # 4. Generate final answer
        print("Generating final answer...")
        final_prompt = self._create_generation_prompt(query, results)
        results["final_answer"] = self.llm.invoke(final_prompt).content
        print("✓ Answer generated\n")
        
        return results
    
    def _create_generation_prompt(self, query: str, contexts: Dict) -> str:
        """Create prompt for final answer generation"""
        prompt = f"""You are a CRM expert assistant. Answer the following question using the provided contexts.

Question: {query}

"""
        
        if contexts.get("vector_context"):
            prompt += f"""
Vector Search Context (Semantic Similarity):
{contexts["vector_context"][:2000]}

"""
        
        if contexts.get("graph_context"):
            prompt += f"""
Graph Database Context (Relationships):
{contexts["graph_context"][:1000]}

"""
        
        prompt += """
Please provide a comprehensive answer that:
1. Synthesizes information from all available contexts
2. Highlights any relationships or patterns found
3. Provides specific examples when available
4. Notes any conflicting information

Answer:"""
        
        return prompt


def create_sample_crm_documents() -> List[CRMDocument]:
    """Create sample CRM documents for demonstration"""
    return [
        CRMDocument(
            content="""Customer John Smith contacted support on 2024-01-15 regarding issues 
            with the Enterprise CRM dashboard. The customer reported that data exports were 
            failing intermittently. After investigation, the support team identified a 
            database connection timeout issue. The problem was resolved by increasing 
            connection pool size. Customer satisfaction: High.""",
            metadata={
                "id": "doc_001",
                "date": "2024-01-15",
                "category": "support_ticket",
                "priority": "high",
                "status": "resolved"
            },
            doc_type="support_ticket"
        ),
        CRMDocument(
            content="""Sales opportunity closed with Acme Corporation for $150,000 annual 
            contract. Product: Enterprise CRM Suite with Advanced Analytics module. 
            Decision makers: Jane Doe (CTO), Bob Wilson (VP Sales). Key factors: 
            integration capabilities, reporting features, and customer support quality. 
            Contract signed on 2024-01-20.""",
            metadata={
                "id": "doc_002",
                "date": "2024-01-20",
                "category": "sales_record",
                "amount": 150000,
                "customer": "Acme Corporation"
            },
            doc_type="sales_data"
        ),
        CRMDocument(
            content="""Customer feedback from TechStart Inc: 'The new mobile app features 
            have significantly improved our field sales team productivity. The offline mode 
            works flawlessly. However, we would like to see better customization options 
            for the dashboard widgets.' Product: Mobile CRM App. Rating: 4.5/5.""",
            metadata={
                "id": "doc_003",
                "date": "2024-01-18",
                "category": "customer_feedback",
                "rating": 4.5,
                "customer": "TechStart Inc"
            },
            doc_type="customer_interaction"
        ),
        CRMDocument(
            content="""Product update: CRM Analytics Dashboard v2.5 released. New features 
            include predictive lead scoring, automated report generation, and enhanced 
            data visualization. Compatible with Enterprise and Professional tiers. 
            Roll-out completed for 95% of customers. Known issue: Export to PDF may 
            timeout for reports over 100 pages.""",
            metadata={
                "id": "doc_004",
                "date": "2024-01-22",
                "category": "product_update",
                "version": "2.5"
            },
            doc_type="product_information"
        ),
        CRMDocument(
            content="""Training session conducted for Acme Corporation team on 2024-01-25. 
            Topics covered: dashboard customization, report creation, data import/export, 
            and API integration. Attendees: 15 users including Jane Doe and Bob Wilson. 
            Follow-up session scheduled for advanced features.""",
            metadata={
                "id": "doc_005",
                "date": "2024-01-25",
                "category": "training",
                "customer": "Acme Corporation",
                "attendees": 15
            },
            doc_type="customer_interaction"
        )
    ]


def main():
    """Main execution function"""
    print("\n" + "="*70)
    print("Multi-Modal RAG for CRM Industry - Example Implementation")
    print("="*70 + "\n")
    
    # Check for API key
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("⚠ Warning: OPENAI_API_KEY not found in environment variables")
        print("Please set your API key:")
        print("  export OPENAI_API_KEY='your-api-key'  # Mac/Linux")
        print("  set OPENAI_API_KEY=your-api-key       # Windows")
        return
    
    # Initialize pipeline (without Neo4j for this example)
    print("Initializing Multi-Modal RAG Pipeline...")
    pipeline = MultiModalRAGPipeline(
        openai_api_key=api_key
        # For full functionality with graph database, add:
        # neo4j_url="bolt://localhost:7687",
        # neo4j_user="neo4j",
        # neo4j_password="your-password"
    )
    
    # Create and ingest sample documents
    print("\nLoading sample CRM documents...")
    documents = create_sample_crm_documents()
    print(f"Created {len(documents)} sample documents")
    
    pipeline.ingest(documents)
    
    # Example queries
    queries = [
        "What issues did John Smith report?",
        "Tell me about recent sales deals with Acme Corporation",
        "What new features were released in the latest product update?",
        "Which customers have provided feedback about mobile features?"
    ]
    
    print("\n" + "="*70)
    print("EXAMPLE QUERIES AND RESPONSES")
    print("="*70)
    
    for i, query in enumerate(queries, 1):
        print(f"\n\n{'='*70}")
        print(f"Query {i}/{len(queries)}: {query}")
        print("="*70)
        
        # Generate response
        result = pipeline.generate_response(
            query,
            use_vector=True,
            use_graph=False,  # Set to True if Neo4j is configured
            use_hybrid=False   # Set to True if Neo4j is configured
        )
        
        print("\n[Vector Search Context Preview]")
        if result["vector_context"]:
            preview = result["vector_context"][:300] + "..."
            print(preview)
        else:
            print("N/A")
        
        print("\n[Final Answer]")
        print(result["final_answer"])
        print()
    
    print("\n" + "="*70)
    print("Demo complete! Check out the documentation for more features:")
    print("- README.md - Complete documentation")
    print("- QUICKSTART.md - Quick setup guide")
    print("- retrieval_strategy_examples.md - Detailed examples")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
