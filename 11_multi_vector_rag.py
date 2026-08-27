"""
Module 11: Advanced RAG - Multi-Vector & Summary Retrieval
Workshop Session: SRMIST Ramapuram - GenAI & RAG Workshop

What this script teaches:
  1. The chunk-size dilemma: Large chunks have full context but noisy vectors; small chunks have sharp vectors but miss context.
  2. MultiVectorRetriever: Index concise 2-sentence summaries in FAISS, but retrieve FULL parent documents.
  3. Achieving high precision vector search with complete, un-truncated context for LLM generation.
"""

import os
import sys
import warnings

warnings.filterwarnings("ignore")
os.environ["USER_AGENT"] = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120.0.0.0"

# Fix Windows console UTF-8 output
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import requests
import bs4
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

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

MODEL_NAME = "gpt-4.1-nano"
EMBED_MODEL = "text-embedding-3-small"
CHUNK_SIZE = 600
CHUNK_OVERLAP = 80

llm = ChatOpenAI(model=MODEL_NAME, base_url=BASE_URL, api_key=API_KEY, temperature=0.1)
embeddings = OpenAIEmbeddings(model=EMBED_MODEL, base_url=BASE_URL, api_key=API_KEY)


# ═══════════════════════════════════════════════════════════════════════════
# 2. MULTI-VECTOR RETRIEVER CLASS
# ═══════════════════════════════════════════════════════════════════════════

class MultiVectorRetriever(BaseRetriever):
    vectorstore: any
    docstore: dict
    id_key: str = "doc_id"
    k: int = 2

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun = None
    ) -> list[Document]:
        sub_docs = self.vectorstore.similarity_search(query, k=self.k)
        ids = []
        for d in sub_docs:
            if self.id_key in d.metadata:
                ids.append(d.metadata[self.id_key])
        unique_ids = list(dict.fromkeys(ids))
        return [self.docstore[i] for i in unique_ids if i in self.docstore]


# ═══════════════════════════════════════════════════════════════════════════
# 3. SETUP MULTI-VECTOR RETRIEVAL
# ═══════════════════════════════════════════════════════════════════════════

def create_summaries(texts: list[Document]) -> list[str]:
    print(f"\n[Multi-Vector] Generating summaries for {len(texts)} chunks using {MODEL_NAME}...")
    summary_prompt = ChatPromptTemplate.from_template(
        "Summarize the key facts in this passage in 2 concise sentences:\n\n{text}"
    )
    summary_chain = summary_prompt | llm | StrOutputParser()
    return summary_chain.batch([{"text": doc.page_content} for doc in texts], {"max_concurrency": 5})


def setup_multivector_system(texts: list[Document]):
    summaries = create_summaries(texts)

    id_key = "doc_id"
    doc_ids = [f"doc_{i}" for i in range(len(texts))]
    docstore = {doc_ids[i]: texts[i] for i in range(len(texts))}

    summary_docs = [
        Document(page_content=s, metadata={id_key: doc_ids[i], "source": texts[i].metadata.get("source", "Doc")})
        for i, s in enumerate(summaries)
    ]

    vectorstore_summaries = FAISS.from_documents(summary_docs, embeddings)

    retriever = MultiVectorRetriever(
        vectorstore=vectorstore_summaries,
        docstore=docstore,
        id_key=id_key,
        k=2
    )

    prompt = ChatPromptTemplate.from_template(
        """You are a helpful and precise AI assistant.
Answer the question based STRICTLY on the retrieved context below.
If the context does not contain enough information, state: "I do not have enough information in the provided document to answer that."

Context:
{context}

Question: {question}

Helpful Answer:"""
    )

    def format_docs(docs):
        return "\n\n".join([f"[Full Parent Chunk #{i+1}]:\n{d.page_content.strip()}" for i, d in enumerate(docs)])

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain, retriever


if __name__ == "__main__":
    print("=" * 70)
    print("      MODULE 11: ADVANCED RAG - MULTI-VECTOR RETRIEVAL")
    print("=" * 70)
    print(f"  Base URL    : {BASE_URL}")
    print(f"  LLM Model   : {MODEL_NAME}")
    print(f"  Embed Model : {EMBED_MODEL}\n")

    # Sample Document Chunks
    sample_chunks = [
        Document(
            page_content="""
            SRM Institute of Science and Technology (SRMIST), Ramapuram Campus in Chennai is NAAC A++ accredited.
            The institution offers world-class academic programs in Computer Science, Artificial Intelligence & Data Science,
            and Information Technology. Placements exceed 95% with top marquee salary packages reaching 45 LPA.
            """,
            metadata={"source": "srmist_overview.docx"}
        ),
        Document(
            page_content="""
            The Department of AI & Data Science features a High-Performance Computing (HPC) AI Lab equipped with NVIDIA RTX GPUs.
            In partnership with NavigateLabs AI, the department conducts intensive workshops on Generative AI,
            Retrieval-Augmented Generation (RAG) pipelines, Vector Databases (FAISS, Annoy, Pinecone), and LLM Agents.
            """,
            metadata={"source": "srmist_ai_labs.docx"}
        ),
    ]

    rag_chain, retriever = setup_multivector_system(sample_chunks)

    test_query = "What computing lab facilities and workshop topics are offered at SRMIST Ramapuram?"
    print("\n" + "=" * 70)
    print(f"  QUESTION: \"{test_query}\"")
    print("=" * 70)

    retrieved = retriever.invoke(test_query)
    print(f"\n[Multi-Vector Retrieved Full Parents]:")
    for i, doc in enumerate(retrieved, 1):
        print(f"  Parent #{i} ({len(doc.page_content)} chars): \"{doc.page_content.strip()[:140]}...\"\n")

    print("[Grounded LLM Answer]:")
    ans = rag_chain.invoke(test_query)
    print(f"  {ans}\n")

    print("=" * 70)
    print("  Module 11 completed successfully!")
    print("=" * 70)
