"""
Module 07: Simple RAG Baseline Pipeline (LangChain LCEL)
Workshop Session: SRMIST Ramapuram - GenAI & RAG Workshop

What this script teaches:
  1. The core anatomy of a RAG pipeline (Ingest -> Chunk -> Embed -> Retrieve -> Generate).
  2. Building an end-to-end RAG chain using modern LangChain Expression Language (LCEL).
  3. Grounding and Anti-Hallucination prompt engineering.
"""

import os
import sys
import warnings

warnings.filterwarnings("ignore")

# Fix Windows console UTF-8 output
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# ═══════════════════════════════════════════════════════════════════════════
# 1. CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════

load_dotenv()

BASE_URL = os.getenv("NEXUSAI_API_BASE", os.getenv("OPENAI_API_BASE", "https://apidev.navigatelabsai.com/v1"))
API_KEY = os.getenv("NEXUSAI_API_KEY", os.getenv("OPENAI_API_KEY", ""))

if not API_KEY:
    print("\n[!] Error: NEXUSAI_API_KEY is not set.")
    print("    Please copy .env.example to .env and configure your NEXUSAI_API_KEY.")
    sys.exit(1)

LLM_MODEL = "gpt-4.1-nano"
EMBEDDING_MODEL = "text-embedding-3-small"

embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL, base_url=BASE_URL, api_key=API_KEY)
llm = ChatOpenAI(model=LLM_MODEL, base_url=BASE_URL, api_key=API_KEY, temperature=0.1)

# ═══════════════════════════════════════════════════════════════════════════
# 2. RAW KNOWLEDGE BASE
# ═══════════════════════════════════════════════════════════════════════════

RAW_DOCUMENTS = [
    Document(
        page_content="""
        SRM Institute of Science and Technology (SRMIST), Ramapuram Campus, Chennai, is accredited with NAAC A++ grade.
        The campus offers premier B.Tech and M.Tech programs in Computer Science & Engineering (CSE),
        Artificial Intelligence & Data Science (AI & DS), and Information Technology (IT).
        The institution maintains an exceptional 95%+ placement rate with top marquee offers reaching 45 LPA.
        """,
        metadata={"source": "srmist_overview.md"}
    ),
    Document(
        page_content="""
        SRMIST Ramapuram features a dedicated High-Performance Computing (HPC) AI Lab equipped with NVIDIA RTX GPUs.
        In collaboration with NavigateLabs AI, the campus conducts hands-on workshops on Generative AI,
        Retrieval-Augmented Generation (RAG) pipelines, Vector Databases (FAISS, Annoy, Pinecone), and LLM Agents.
        """,
        metadata={"source": "srmist_ai_labs.md"}
    ),
    Document(
        page_content="""
        Retrieval-Augmented Generation (RAG) is an AI architecture that enhances Large Language Models (LLMs)
        by retrieving relevant facts from an external knowledge base before generating a response. This mitigates
        hallucinations, keeps answers grounded in verified facts, and allows LLMs to access private campus or enterprise data.
        """,
        metadata={"source": "rag_fundamentals.md"}
    ),
]


# ═══════════════════════════════════════════════════════════════════════════
# 3. BUILD LCEL RAG PIPELINE
# ═══════════════════════════════════════════════════════════════════════════

def build_simple_rag(documents):
    # 1. Chunking
    splitter = RecursiveCharacterTextSplitter(chunk_size=350, chunk_overlap=50)
    chunks = splitter.split_documents(documents)

    # 2. Embedding & Vector Store
    vectorstore = FAISS.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

    # 3. Grounded Prompt Template
    prompt = ChatPromptTemplate.from_template(
        """You are a helpful and knowledgeable AI assistant.
Answer the user's question based strictly and ONLY on the provided context below.
If the context does not contain enough information, state: "I do not have enough information in the provided context to answer that."

Context:
{context}

Question: {question}

Helpful Answer:"""
    )

    def format_docs(docs):
        return "\n\n".join([f"[{d.metadata.get('source', 'Doc')}]: {d.page_content.strip()}" for d in docs])

    # 4. LCEL Chain
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain, retriever


if __name__ == "__main__":
    print("=" * 70)
    print("      MODULE 07: SIMPLE RAG BASELINE PIPELINE (LangChain LCEL)")
    print("=" * 70)
    print(f"  Base URL    : {BASE_URL}")
    print(f"  LLM Model   : {LLM_MODEL}")
    print(f"  Embed Model : {EMBEDDING_MODEL}\n")

    rag_chain, retriever = build_simple_rag(RAW_DOCUMENTS)

    # Test Queries
    queries = [
        "What academic programs and placement statistics are available at SRMIST Ramapuram?",
        "What lab facilities and AI workshops does SRMIST Ramapuram conduct with NavigateLabs AI?",
        "What is the capital city of France?",  # Out-of-context anti-hallucination test
    ]

    for q in queries:
        print("\n" + "=" * 70)
        print(f"  QUESTION: \"{q}\"")
        print("=" * 70)

        # Show retrieved context
        docs = retriever.invoke(q)
        print(f"\n[Retrieved Context - Top {len(docs)} Chunks]:")
        for i, d in enumerate(docs, 1):
            print(f"  Chunk #{i} [{d.metadata.get('source')}]: \"{d.page_content.strip()[:140]}...\"")

        # Generate answer
        print("\n[Grounded LLM Answer]:")
        answer = rag_chain.invoke(q)
        print(f"  {answer}\n")

    print("=" * 70)
    print("  Module 07 completed successfully!")
    print("=" * 70)
