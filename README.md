# Multi-Modal RAG System for CRM Industry

A production-ready implementation of Multi-Modal Retrieval-Augmented Generation (RAG) combining vector search, graph databases, and hybrid retrieval strategies specifically designed for Customer Relationship Management systems.

## 🎯 Overview

This system addresses the limitations of single-modality RAG by combining:
- **Vector Search**: Semantic similarity using embeddings
- **Graph Database**: Relationship and entity connection traversal
- **Hybrid Retrieval**: Intersection of both approaches for maximum relevance

## 🏗️ Architecture Components

### 1. Vector Store Manager
- Handles document ingestion and chunking
- Creates embeddings using OpenAI's embedding models
- Performs similarity-based retrieval

### 2. Graph Store Manager
- Builds knowledge graphs in Neo4j
- Creates entity nodes (Customers, Products, Issues, etc.)
- Establishes relationships between entities

### 3. Keyword Extractor
- LLM-powered entity and keyword extraction
- Domain-specific focus on CRM concepts
- Enriches documents with metadata

### 4. Hybrid Retriever
- Combines vector and graph retrieval
- Identifies documents appearing in both result sets
- Provides multi-perspective context

## 📋 Prerequisites

- Python 3.9 or higher
- OpenAI API key
- Neo4j database (optional, for graph functionality)
- 8GB+ RAM recommended

## 🚀 Quick Start

### 1. Installation

```bash
# Clone or download the repository
git clone <your-repo-url>
cd multimodal-rag-crm

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download spaCy model
python -m spacy download en_core_web_sm
```

### 2. Configuration

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_openai_api_key_here

# Optional: Neo4j Configuration
NEO4J_URL=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password_here
```

### 3. Running the Example

```bash
python crm_multimodal_rag.py
```

This will:
1. Initialize the multi-modal RAG pipeline
2. Ingest sample CRM documents
3. Execute example queries
4. Display results from different retrieval strategies

## 💡 Usage Examples

### Basic Usage (Vector-Only)

```python
from crm_multimodal_rag import MultiModalRAGPipeline, CRMDocument

# Initialize pipeline
pipeline = MultiModalRAGPipeline(
    openai_api_key="your-api-key"
)

# Create documents
documents = [
    CRMDocument(
        content="Customer John reported login issues...",
        metadata={"id": "doc_001", "type": "support_ticket"},
        doc_type="support_ticket"
    )
]

# Ingest
pipeline.ingest(documents)

# Query
result = pipeline.generate_response(
    "What issues did customers report?",
    use_vector=True,
    use_graph=False
)

print(result["final_answer"])
```

### Advanced Usage (Full Multi-Modal)

```python
# Initialize with Neo4j
pipeline = MultiModalRAGPipeline(
    openai_api_key="your-api-key",
    neo4j_url="bolt://localhost:7687",
    neo4j_user="neo4j",
    neo4j_password="password"
)

# Ingest documents
pipeline.ingest(documents)

# Multi-modal query
result = pipeline.generate_response(
    "Which customers purchased Product X and reported issues?",
    use_vector=True,
    use_graph=True,
    use_hybrid=True
)

# Access different contexts
print("Vector Context:", result["vector_context"])
print("Graph Context:", result["graph_context"])
print("Final Answer:", result["final_answer"])
```

## 📊 Sample Data Structure

### CRMDocument Format

```python
CRMDocument(
    content="The actual text content of the document",
    metadata={
        "id": "unique_identifier",
        "date": "2024-01-15",
        "category": "support_ticket",
        "priority": "high",
        "customer": "Customer Name"
    },
    doc_type="support_ticket"  # Options: support_ticket, sales_data, 
                                # customer_interaction, product_information
)
```

## 🔧 Configuration Options

### Text Splitter Configuration

```python
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,        # Characters per chunk
    chunk_overlap=200,      # Overlap between chunks
    separators=["\n\n", "\n", ".", " "]
)
```

### Retrieval Parameters

```python
# Vector retrieval
vector_docs = vector_manager.retrieve(
    query="search query",
    k=5,                    # Number of results
    filter_dict={"category": "support_ticket"}  # Metadata filtering
)

# Graph retrieval
graph_results = graph_manager.retrieve(
    query="search query",
    llm=llm_instance
)
```

## 🎨 Customization

### Adding Custom Document Types

```python
# Define new document type
doc = CRMDocument(
    content="...",
    metadata={
        "id": "doc_new_001",
        "custom_field": "custom_value"
    },
    doc_type="custom_type"
)
```

### Extending Entity Extraction

```python
# Modify KeywordExtractor for domain-specific entities
entity_prompt = PromptTemplate(
    input_variables=["text"],
    template="""Extract entities specific to your domain:
    - Custom Entity Type 1
    - Custom Entity Type 2
    
    Text: {text}
    """
)
```

### Custom Graph Schema

```python
# Add new node types
query = """
MERGE (n:NewNodeType {name: $name})
SET n.custom_property = $value
"""
graph.query(query, {"name": "...", "value": "..."})

# Add new relationship types
query = """
MATCH (a:NodeType1 {id: $id1})
MATCH (b:NodeType2 {id: $id2})
MERGE (a)-[:CUSTOM_RELATIONSHIP]->(b)
"""
```

## 📈 Performance Optimization

### Batch Processing

```python
# Process documents in batches
batch_size = 50
for i in range(0, len(documents), batch_size):
    batch = documents[i:i + batch_size]
    pipeline.ingest(batch)
```

### Caching Strategy

```python
# Implement query result caching
from functools import lru_cache

@lru_cache(maxsize=100)
def cached_retrieve(query: str):
    return pipeline.generate_response(query)
```

### Parallel Processing

```python
import concurrent.futures

def process_query(query):
    return pipeline.generate_response(query)

queries = ["query1", "query2", "query3"]
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
    results = list(executor.map(process_query, queries))
```

## 🧪 Testing

Run the test suite:

```bash
# Unit tests
python -m pytest tests/test_vector_manager.py
python -m pytest tests/test_graph_manager.py

# Integration tests
python -m pytest tests/test_integration.py

# Performance tests
python -m pytest tests/test_performance.py
```

## 🔍 Monitoring and Debugging

### Enable Verbose Logging

```python
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# In your code
logger.info("Processing query: %s", query)
```

### Graph Query Debugging

```python
# Enable verbose mode for Cypher queries
chain = GraphCypherQAChain.from_llm(
    llm=llm,
    graph=graph,
    verbose=True  # Shows generated Cypher queries
)
```

## 📚 Additional Resources

- **Blog Post**: See `multimodal_rag_crm_blog.md` for detailed explanation
- **LangChain Documentation**: https://python.langchain.com/docs/
- **Neo4j Cypher Guide**: https://neo4j.com/docs/cypher-manual/
- **OpenAI Embeddings**: https://platform.openai.com/docs/guides/embeddings

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- Additional vector store backends (Pinecone, Weaviate, Qdrant)
- Support for other graph databases (ArangoDB, Amazon Neptune)
- Enhanced entity extraction with custom NER models
- Query optimization strategies
- Frontend UI for visualization

## 📝 License

MIT License - see LICENSE file for details

## 🐛 Troubleshooting

### Common Issues

**Issue**: "No module named 'langchain'"
```bash
pip install langchain langchain-community langchain-openai
```

**Issue**: Neo4j connection errors
```bash
# Check Neo4j is running
neo4j status

# Verify connection credentials in .env file
```

**Issue**: OpenAI API rate limits
```python
# Implement exponential backoff
from tenacity import retry, wait_exponential

@retry(wait=wait_exponential(multiplier=1, min=4, max=10))
def call_with_retry():
    return llm.invoke(prompt)
```

**Issue**: Memory errors with large documents
```python
# Reduce chunk size or batch size
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,  # Smaller chunks
    chunk_overlap=100
)
```

## 📞 Support

For questions and issues:
- Open an issue on GitHub
- Check existing issues for solutions
- Review the blog post for architectural details

## 🎯 Roadmap

- [ ] Add support for multimodal documents (images, PDFs)
- [ ] Implement re-ranking algorithms
- [ ] Add temporal awareness for time-based queries
- [ ] Create web UI for query interface
- [ ] Add evaluation metrics and benchmarking
- [ ] Implement federated knowledge graphs
- [ ] Add real-time ingestion pipeline

---

**Author**: Denis Pendrick  
**Version**: 1.0.0  
**Last Updated**: December 2024
