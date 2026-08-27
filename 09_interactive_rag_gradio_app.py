"""
Module 09: Full Interactive Multi-Source RAG Web Application (Gradio)
Workshop Session: SRMIST Ramapuram - GenAI & RAG Workshop

What this app provides:
  1. Tab 1: Ingestion (Upload PDF, Word, CSV, TXT, or scrape any Website URL).
  2. Tab 2: Interactive Chat (Chatbot UI with source provenance & chunk inspection).
  3. Tab 3: Model & API Settings (Model selector, chunk sliders, top-k).
  4. One-click preset loader for SRMIST sample files.
"""

import os
import sys
import warnings

warnings.filterwarnings("ignore")
os.environ["USER_AGENT"] = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) RAG-Workshop-Bot/1.0"

# Fix Windows console UTF-8 output
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import gradio as gr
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

DEFAULT_BASE_URL = os.getenv("OPENAI_API_BASE", "https://apidev.navigatelabsai.com/v1")
DEFAULT_API_KEY = os.getenv("OPENAI_API_KEY", "sk-hORStQgA7wyhO3PQZ6gdpg")
DEFAULT_LLM_MODEL = "gpt-4.1-nano"
DEFAULT_EMBED_MODEL = "text-embedding-3-small"

CURRENT_VECTORSTORE = None
CURRENT_RETRIEVER = None
CURRENT_RAG_CHAIN = None

# ═══════════════════════════════════════════════════════════════════════════
# 2. DOCUMENT LOADERS
# ═══════════════════════════════════════════════════════════════════════════

def load_pdf_file(file_path):
    try:
        return PyPDFLoader(file_path).load()
    except Exception:
        import pymupdf
        doc = pymupdf.open(file_path)
        return [Document(page_content=p.get_text(), metadata={"source": os.path.basename(file_path), "page": i+1, "type": "PDF"}) for i, p in enumerate(doc) if p.get_text().strip()]

def load_docx_file(file_path):
    import docx
    doc = docx.Document(file_path)
    lines = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            row_str = " | ".join([c.text.strip() for c in row.cells if c.text.strip()])
            if row_str:
                lines.append(row_str)
    return [Document(page_content="\n\n".join(lines), metadata={"source": os.path.basename(file_path), "type": "Word"})]

def load_csv_file(file_path):
    df = pd.read_csv(file_path)
    return [Document(page_content=f"Record #{i+1}: " + " | ".join([f"{col}: {val}" for col, val in row.items() if pd.notna(val)]), metadata={"source": os.path.basename(file_path), "row": i+1, "type": "CSV"}) for i, row in df.iterrows()]

def load_web_url(url):
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120.0.0.0"}
    resp = requests.get(url, headers=headers, timeout=12)
    resp.raise_for_status()
    soup = bs4.BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
        tag.decompose()
    title = soup.title.string.strip() if soup.title else url
    paragraphs = [p.get_text().strip() for p in soup.find_all(["h1", "h2", "h3", "p"]) if len(p.get_text().strip()) > 25]
    return [Document(page_content="\n\n".join(paragraphs), metadata={"source": url, "title": title, "type": "Web"})]


# ═══════════════════════════════════════════════════════════════════════════
# 3. RAG PIPELINE BUILDER
# ═══════════════════════════════════════════════════════════════════════════

def build_vectorstore_and_chain(raw_docs, chunk_size, chunk_overlap, base_url, api_key, llm_model, embed_model, top_k):
    global CURRENT_VECTORSTORE, CURRENT_RETRIEVER, CURRENT_RAG_CHAIN

    if not raw_docs:
        return "No documents provided to index.", ""

    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(raw_docs)

    embeddings = OpenAIEmbeddings(model=embed_model, openai_api_base=base_url, openai_api_key=api_key)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})

    llm = ChatOpenAI(model=llm_model, openai_api_base=base_url, openai_api_key=api_key, temperature=0.1)

    prompt = ChatPromptTemplate.from_template(
        """You are a helpful, precise AI assistant.
Answer the question based STRICTLY on the provided context below.
Cite the source file or section for each key fact mentioned.
If the context does not contain enough information, state: "I do not have enough information in the provided knowledge base to answer that."

Context:
{context}

Question: {question}

Helpful Answer:"""
    )

    def format_docs(docs):
        return "\n\n".join([f"[{d.metadata.get('source', 'Doc')}]:\n{d.page_content.strip()}" for d in docs])

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    CURRENT_VECTORSTORE = vectorstore
    CURRENT_RETRIEVER = retriever
    CURRENT_RAG_CHAIN = rag_chain

    summary = (
        f"Indexed Successfully!\n"
        f"- Total Raw Sources: {len(raw_docs)}\n"
        f"- Total Chunks Created: {len(chunks)}\n"
        f"- Embedding Model: {embed_model} (1536-d)\n"
        f"- LLM Model: {llm_model}\n"
    )

    preview = "\n\n---\n\n".join([
        f"[Chunk #{i+1} | {c.metadata.get('source')}]:\n{c.page_content[:180]}..."
        for i, c in enumerate(chunks[:4])
    ])
    return summary, preview


# ═══════════════════════════════════════════════════════════════════════════
# 4. EVENT HANDLERS
# ═══════════════════════════════════════════════════════════════════════════

def handle_ingest(files, url_input, chunk_size, chunk_overlap, base_url, api_key, llm_model, embed_model, top_k):
    all_docs = []
    if files:
        for f in files:
            fpath = f.name if hasattr(f, 'name') else str(f)
            ext = os.path.splitext(fpath)[1].lower()
            if ext == ".pdf":
                all_docs.extend(load_pdf_file(fpath))
            elif ext in [".docx", ".doc"]:
                all_docs.extend(load_docx_file(fpath))
            elif ext == ".csv":
                all_docs.extend(load_csv_file(fpath))
            elif ext in [".txt", ".md"]:
                with open(fpath, "r", encoding="utf-8") as file_obj:
                    all_docs.append(Document(page_content=file_obj.read(), metadata={"source": os.path.basename(fpath), "type": "Text"}))

    if url_input and url_input.strip():
        all_docs.extend(load_web_url(url_input.strip()))

    if not all_docs:
        return "Please upload at least one file or enter a valid URL.", ""

    return build_vectorstore_and_chain(all_docs, chunk_size, chunk_overlap, base_url, api_key, llm_model, embed_model, top_k)


def handle_load_samples(chunk_size, chunk_overlap, base_url, api_key, llm_model, embed_model, top_k):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    sample_dir = os.path.join(script_dir, "sample_data", "sample_docs")

    all_docs = []
    for f in os.listdir(sample_dir):
        fpath = os.path.join(sample_dir, f)
        ext = os.path.splitext(f)[1].lower()
        if ext == ".pdf":
            all_docs.extend(load_pdf_file(fpath))
        elif ext == ".docx":
            all_docs.extend(load_docx_file(fpath))
        elif ext == ".csv":
            all_docs.extend(load_csv_file(fpath))

    return build_vectorstore_and_chain(all_docs, chunk_size, chunk_overlap, base_url, api_key, llm_model, embed_model, top_k)


def handle_chat(message, history):
    global CURRENT_RAG_CHAIN, CURRENT_RETRIEVER
    history = history or []
    if not message or not message.strip():
        return history

    if not CURRENT_RAG_CHAIN or not CURRENT_RETRIEVER:
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": "⚠️ Please build/index documents first in Tab 1 before asking questions."})
        return history

    try:
        retrieved = CURRENT_RETRIEVER.invoke(message)
        ans = CURRENT_RAG_CHAIN.invoke(message)

        sources_md = "\n\n---\n**📚 Retrieved Sources:**\n"
        for i, d in enumerate(retrieved, 1):
            src = d.metadata.get("source", "Doc")
            snippet = d.page_content.strip()[:140]
            sources_md += f"* **[#{i} - {src}]**: *\"{snippet}...\"*\n"

        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": f"{ans}\n{sources_md}"})
        return history
    except Exception as e:
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": f"❌ Error: {str(e)}"})
        return history


# ═══════════════════════════════════════════════════════════════════════════
# 5. GRADIO UI LAYOUT
# ═══════════════════════════════════════════════════════════════════════════

with gr.Blocks(title="SRMIST GenAI RAG Application", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # SRMIST Ramapuram - Multi-Source RAG Application
        ### Powered by LangChain, FAISS & NavigateLabs Multi-Model Gateway
        **Supported Formats:** PDF (`.pdf`), Word (`.docx`), CSV (`.csv`), Text (`.txt`), & Live Web URLs.
        """
    )

    with gr.Tabs():
        # TAB 1: INGESTION
        with gr.Tab("1. Ingest Knowledge Base"):
            with gr.Row():
                with gr.Column(scale=1):
                    file_input = gr.File(label="Upload Documents (PDF, Word, CSV, TXT)", file_count="multiple")
                    url_input = gr.Textbox(label="Or Scrape Web URL", placeholder="https://srmrmp.edu.in/")
                    with gr.Row():
                        chunk_size_slider = gr.Slider(minimum=100, maximum=1500, value=400, step=50, label="Chunk Size")
                        chunk_overlap_slider = gr.Slider(minimum=0, maximum=300, value=60, step=10, label="Chunk Overlap")
                    with gr.Row():
                        ingest_btn = gr.Button("Build Vector Store", variant="primary", scale=2)
                        sample_btn = gr.Button("Load SRMIST Sample Docs", variant="secondary", scale=1)

                with gr.Column(scale=1):
                    status_out = gr.Textbox(label="Vector Store Status", lines=7)
                    preview_out = gr.Textbox(label="Chunks Preview", lines=7)

        # TAB 2: CHAT
        with gr.Tab("2. Interactive RAG Chat"):
            chatbot = gr.Chatbot(label="RAG Conversation", height=450)
            with gr.Row():
                msg_in = gr.Textbox(label="Ask a question grounded in your indexed knowledge base:", scale=4)
                send_btn = gr.Button("Send", variant="primary", scale=1)
                clear_btn = gr.Button("Clear Chat", scale=1)

            gr.Examples(
                examples=[
                    "What academic programs and placement records are available at SRMIST Ramapuram?",
                    "What computing lab facilities and AI workshops does SRMIST Ramapuram conduct?",
                    "Which SRMIST Ramapuram student worked on 'Financial Document QA Agent' and what was their grade?",
                    "What is the capital of France?",
                ],
                inputs=msg_in
            )

        # TAB 3: SETTINGS
        with gr.Tab("3. Model Settings"):
            with gr.Row():
                base_url_in = gr.Textbox(label="OpenAI-Compatible Base URL", value=DEFAULT_BASE_URL)
                api_key_in = gr.Textbox(label="API Key", value=DEFAULT_API_KEY, type="password")
            with gr.Row():
                llm_dropdown = gr.Dropdown(label="LLM Model", choices=["gpt-4.1-nano", "llama-3.1-8b-instant", "claude-sonnet-4-5"], value=DEFAULT_LLM_MODEL)
                embed_dropdown = gr.Dropdown(label="Embedding Model", choices=["text-embedding-3-small"], value=DEFAULT_EMBED_MODEL)
                top_k_slider = gr.Slider(minimum=1, maximum=10, value=2, step=1, label="Top-K Chunks to Retrieve")

    # Wire Events
    ingest_btn.click(
        fn=handle_ingest,
        inputs=[file_input, url_input, chunk_size_slider, chunk_overlap_slider, base_url_in, api_key_in, llm_dropdown, embed_dropdown, top_k_slider],
        outputs=[status_out, preview_out]
    )

    sample_btn.click(
        fn=handle_load_samples,
        inputs=[chunk_size_slider, chunk_overlap_slider, base_url_in, api_key_in, llm_dropdown, embed_dropdown, top_k_slider],
        outputs=[status_out, preview_out]
    )

    def submit_and_clear(user_msg, hist):
        new_hist = handle_chat(user_msg, hist)
        return "", new_hist

    msg_in.submit(submit_and_clear, [msg_in, chatbot], [msg_in, chatbot])
    send_btn.click(submit_and_clear, [msg_in, chatbot], [msg_in, chatbot])
    clear_btn.click(lambda: None, None, chatbot, queue=False)

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("  Starting SRMIST Gradio RAG Web Application...")
    print("  Open URL: http://127.0.0.1:7860 in your browser!")
    print("=" * 70 + "\n")
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
