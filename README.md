# Retrieval-Augmented Generation (RAG) Engineering Toolkit
### Built by NavigateLabs AI

A complete, production-ready curriculum and reference codebase for mastering **Retrieval-Augmented Generation (RAG)**, Vector Databases, and LLM Applications using **LangChain, FAISS, Pinecone, Gradio, and RAGAS**.

---

## Curriculum & Sequenced Hands-on Modules

| Module | File | Topic & Key Concepts |
| :---: | :--- | :--- |
| **01** | `01_word_embeddings_2d.py` | **Word Embeddings & 2D Vector Geometry**: Semantic clustering, Cosine similarity, vector arithmetic ($King - Man + Woman \approx Queen$). |
| **02** | `02_multimodal_embeddings.py` | **Multi-Modal Embeddings**: Word (`nn.Embedding`), Sentence (`all-MiniLM-L6-v2`), and Image (`ResNet-18` 512-d visual vectors). |
| **03** | `03_text_similarity_search.py` | **Text & Paragraph Vector Search**: Dense semantic search with Cosine Similarity and Euclidean distance. |
| **04** | `04_image_similarity_search.py` | **Deep Visual Similarity Search**: Visual nearest-neighbor search using deep image feature embeddings. |
| **05** | `05_faiss_vector_indexing.py` | **Vector Indexing (FAISS & Annoy)**: Exact Flat L2 vs Approximate Nearest Neighbor (ANN) random projection trees in RAM. |
| **06** | `06_pinecone_cloud_vectordb.py` | **Managed Cloud Vector DBs (Pinecone)**: Serverless vector database provisioning, index creation, metadata filtering. |
| **07** | `07_simple_rag_baseline.py` | **Simple RAG Baseline (LCEL)**: Minimal end-to-end RAG chain with LangChain Expression Language and anti-hallucination guardrails. |
| **08** | `08_multi_format_rag_cli.py` | **Multi-Format Configurable RAG**: Auto-detecting loader supporting PDF, Word (`.docx`), CSV spreadsheets, and Web URLs. |
| **09** | `09_interactive_rag_gradio_app.py` | **Interactive RAG Web Application**: Full Gradio UI featuring document drag-and-drop, chunk inspection, source attribution, and chat. |
| **10** | `10_query_expansion_rag.py` | **Query Expansion & Multi-Query**: Resolving vocabulary mismatch using LLM query paraphrasing and keyword expansions. |
| **11** | `11_multi_vector_rag.py` | **Multi-Vector & Summary Retrieval**: Indexing sharp chunk summaries in FAISS while retrieving full parent documents for LLM generation. |
| **12** | `12_ragas_evaluation.py` | **RAG Evaluation & Benchmarking (RAGAS)**: Automated evaluation of Faithfulness (anti-hallucination) and Answer Relevancy using LLM-as-a-Judge. |

---

## Quick Start

### 1. Installation

```bash
git clone https://github.com/Navigate-Labs-AI/rag-engineering-toolkit.git
cd rag-engineering-toolkit
pip install -r requirements.txt
```

### 2. Environment Configuration

Copy the example environment file:
```bash
cp .env.example .env
```

Open `.env` and configure your credentials:
```env
NEXUSAI_API_BASE=https://apidev.navigatelabsai.com/v1
NEXUSAI_API_KEY=your_nexusai_api_key_here
PINECONE_API_KEY=your_pinecone_api_key_here
```

### 3. Running Any Module

Run any numbered module directly from the terminal:

```bash
# Example: Run 2D Word Embeddings
python 01_word_embeddings_2d.py

# Example: Run Configurable Multi-Format RAG
python 08_multi_format_rag_cli.py

# Example: Launch Interactive Gradio Web App
python 09_interactive_rag_gradio_app.py

# Example: Benchmark RAG with RAGAS
python 12_ragas_evaluation.py
```

---

## Project Structure

```
rag-engineering-toolkit/
├── sample_data/                        # Shared datasets for demos
│   ├── sample_images/                  # Semantic concept test images
│   └── sample_docs/                    # Sample PDF, DOCX, and CSV files
├── 01_word_embeddings_2d.py
├── 02_multimodal_embeddings.py
├── 03_text_similarity_search.py
├── 04_image_similarity_search.py
├── 05_faiss_vector_indexing.py
├── 06_pinecone_cloud_vectordb.py
├── 07_simple_rag_baseline.py
├── 08_multi_format_rag_cli.py
├── 09_interactive_rag_gradio_app.py
├── 10_query_expansion_rag.py
├── 11_multi_vector_rag.py
├── 12_ragas_evaluation.py
├── requirements.txt
├── .env.example
└── README.md
```

---

## License
MIT License - NavigateLabs AI
