"""
Module 08: Multi-Format Configurable RAG (PDF, Word, CSV, or Web)
Workshop Session: SRMIST Ramapuram - GenAI & RAG Workshop

What this script teaches:
  1. Auto-detecting file formats and dynamically selecting the right LangChain loader:
     - PDF  (.pdf)         -> PyMuPDF / PyPDFLoader
     - Word (.docx)        -> python-docx
     - CSV  (.csv)         -> Pandas Structured Rows
     - Web  (http/https)   -> BeautifulSoup4 Scraper
  2. Generic, domain-agnostic RAG pipeline.
  3. Easy single-variable switching between documents.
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

import pandas as pd
import requests
import bs4
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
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
EMBED_MODEL = "text-embedding-3-small"

# ═══════════════════════════════════════════════════════════════════════════
# 2. AUTO-DETECTING SMART DOCUMENT LOADER
# ═══════════════════════════════════════════════════════════════════════════

def load_source(source_path_or_url: str) -> list[Document]:
    src = source_path_or_url.strip()

    # Web URL
    if src.startswith("http://") or src.startswith("https://"):
        print(f"\n[Loader: Web Scraper] Scraping: {src}...")
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120.0.0.0"}
        try:
            resp = requests.get(src, headers=headers, timeout=10)
            resp.raise_for_status()
            soup = bs4.BeautifulSoup(resp.text, "html.parser")
            for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
                tag.decompose()
            title = soup.title.string.strip() if soup.title else src
            paragraphs = [p.get_text().strip() for p in soup.find_all(["h1", "h2", "h3", "p"]) if len(p.get_text().strip()) > 25]
            content = "\n\n".join(paragraphs)
            return [Document(page_content=content, metadata={"source": src, "title": title, "type": "Web"})]
        except Exception as e:
            print(f"  [!] Web scraping error: {e}")
            return []

    # Local File Path Resolution
    if not os.path.isabs(src):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        candidates = [
            src,
            os.path.join(script_dir, src),
            os.path.join(script_dir, "sample_data", "sample_docs", os.path.basename(src))
        ]
        for c in candidates:
            if os.path.exists(c):
                src = c
                break

    if not os.path.exists(src):
        raise FileNotFoundError(f"File not found: {source_path_or_url}")

    filename = os.path.basename(src)
    ext = os.path.splitext(src)[1].lower()

    if ext == ".pdf":
        print(f"\n[Loader: PDF] Loading '{filename}'...")
        try:
            return PyPDFLoader(src).load()
        except Exception:
            import pymupdf
            doc = pymupdf.open(src)
            return [Document(page_content=p.get_text(), metadata={"source": filename, "page": i+1, "type": "PDF"}) for i, p in enumerate(doc) if p.get_text().strip()]

    elif ext in [".docx", ".doc"]:
        print(f"\n[Loader: Word Document] Loading '{filename}'...")
        import docx
        doc = docx.Document(src)
        lines = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                row_str = " | ".join([c.text.strip() for c in row.cells if c.text.strip()])
                if row_str:
                    lines.append(row_str)
        return [Document(page_content="\n\n".join(lines), metadata={"source": filename, "type": "Word"})]

    elif ext == ".csv":
        print(f"\n[Loader: CSV Spreadsheet] Loading '{filename}'...")
        df = pd.read_csv(src)
        return [Document(page_content=f"Record #{i+1}: " + " | ".join([f"{col}: {val}" for col, val in row.items() if pd.notna(val)]), metadata={"source": filename, "row": i+1, "type": "CSV"}) for i, row in df.iterrows()]

    else:
        print(f"\n[Loader: Text File] Loading '{filename}'...")
        with open(src, "r", encoding="utf-8") as f:
            return [Document(page_content=f.read(), metadata={"source": filename, "type": "Text"})]


# ═══════════════════════════════════════════════════════════════════════════
# 3. GENERIC RAG PIPELINE
# ═══════════════════════════════════════════════════════════════════════════

class MultiFormatRAG:
    def __init__(self, chunk_size=400, chunk_overlap=60, top_k=2):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self.embeddings = OpenAIEmbeddings(model=EMBED_MODEL, base_url=BASE_URL, api_key=API_KEY)
        self.llm = ChatOpenAI(model=LLM_MODEL, base_url=BASE_URL, api_key=API_KEY, temperature=0.1)

    def build_index(self, source_path_or_url: str):
        raw_docs = load_source(source_path_or_url)
        splitter = RecursiveCharacterTextSplitter(chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap)
        chunks = splitter.split_documents(raw_docs)

        print(f"  -> Generated {len(chunks)} text chunks.")
        self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": self.top_k})

        prompt = ChatPromptTemplate.from_template(
            """You are a helpful, precise AI assistant.
Answer the question based STRICTLY on the provided context below.
Cite the source file or section if available.
If the context does not contain enough information, state: "I do not have enough information in the provided document to answer that."

Context:
{context}

Question: {question}

Helpful Answer:"""
        )

        def format_docs(docs):
            return "\n\n".join([f"[{d.metadata.get('source', 'Doc')}]:\n{d.page_content.strip()}" for d in docs])

        self.rag_chain = (
            {"context": self.retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        print("  -> RAG Chain ready for inference!")

    def ask(self, question: str):
        print("\n" + "=" * 70)
        print(f"  QUESTION: \"{question}\"")
        print("=" * 70)

        docs = self.retriever.invoke(question)
        print(f"\n[Retrieved Context - Top {len(docs)} Chunks]:")
        for i, d in enumerate(docs, 1):
            print(f"  Chunk #{i} [{d.metadata.get('source')}]: \"{d.page_content.strip()[:140]}...\"")

        print("\n[Grounded LLM Answer]:")
        ans = self.rag_chain.invoke(question)
        print(f"  {ans}\n")
        return ans


# ═══════════════════════════════════════════════════════════════════════════
# 4. CONFIGURE YOUR DEMO SOURCE HERE
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 70)
    print("      MODULE 08: MULTI-FORMAT CONFIGURABLE RAG PIPELINE")
    print("=" * 70)

    # ───────────────────────────────────────────────────────────────────────
    # SELECT ANY ONE SOURCE TO DEMO (UNCOMMENT THE ONE YOU WANT TO RUN):
    # ───────────────────────────────────────────────────────────────────────
    
    # Option 1: PDF Document
    SELECTED_SOURCE = "ai_handbook.pdf"
    SAMPLE_QUESTION = "What computing lab facilities and workshop modules are mentioned?"

    # Option 2: Word Document (Uncomment to switch)
    # SELECTED_SOURCE = "srmist_info.docx"
    # SAMPLE_QUESTION = "What is the placement record, highest package, and top recruiters?"

    # Option 3: CSV Spreadsheet (Uncomment to switch)
    # SELECTED_SOURCE = "students_projects.csv"
    # SAMPLE_QUESTION = "Which student worked on Financial Document QA Agent and what was their grade?"

    # Option 4: Live Website URL (Uncomment to switch)
    # SELECTED_SOURCE = "https://en.wikipedia.org/wiki/Retrieval-augmented_generation"
    # SAMPLE_QUESTION = "What is the core concept and purpose of RAG?"

    # ───────────────────────────────────────────────────────────────────────
    # RUN PIPELINE
    # ───────────────────────────────────────────────────────────────────────
    rag = MultiFormatRAG(chunk_size=400, chunk_overlap=60, top_k=2)
    rag.build_index(SELECTED_SOURCE)

    rag.ask(SAMPLE_QUESTION)
    rag.ask("What is the capital city of France?")  # Out-of-domain test

    print("=" * 70)
    print("  Module 08 complete! Change 'SELECTED_SOURCE' in code to switch documents.")
    print("=" * 70)
