"""
Module 12: RAG Evaluation & Benchmarking (RAGAS & LangChain)
Workshop Session: SRMIST Ramapuram - GenAI & RAG Workshop

What this script teaches:
  1. Why LLMs need automated mathematical evaluation metrics (LLM-as-a-Judge).
  2. Faithfulness Score: Measuring factual grounding & hallucination rate.
  3. Answer Relevancy Score: Measuring how directly the answer addresses the question.
  4. Generating evaluation scorecards and diagnostic insights.
"""

import os
import sys
import types
import warnings

warnings.filterwarnings("ignore")
os.environ["USER_AGENT"] = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120.0.0.0"

# Fix Windows console UTF-8 output
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Compatibility patch for legacy RAGAS import
if "langchain_community.chat_models.vertexai" not in sys.modules:
    vertexai_mod = types.ModuleType("langchain_community.chat_models.vertexai")
    class DummyChatVertexAI: pass
    vertexai_mod.ChatVertexAI = DummyChatVertexAI
    sys.modules["langchain_community.chat_models.vertexai"] = vertexai_mod

import pandas as pd
from dotenv import load_dotenv
from datasets import Dataset

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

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

llm = ChatOpenAI(model=MODEL_NAME, base_url=BASE_URL, api_key=API_KEY, temperature=0.1)
embeddings = OpenAIEmbeddings(model=EMBED_MODEL, base_url=BASE_URL, api_key=API_KEY)

eval_llm = LangchainLLMWrapper(llm)
eval_embeddings = LangchainEmbeddingsWrapper(embeddings)


# ═══════════════════════════════════════════════════════════════════════════
# 2. BUILD RAG SYSTEM FOR EVALUATION
# ═══════════════════════════════════════════════════════════════════════════

def build_evaluation_rag(pdf_filename="ai_handbook.pdf"):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    pdf_path = os.path.join(script_dir, "sample_data", "sample_docs", pdf_filename)

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found at: {pdf_path}")

    try:
        raw_docs = PyPDFLoader(pdf_path).load()
    except Exception:
        import pymupdf
        doc = pymupdf.open(pdf_path)
        raw_docs = [Document(page_content=p.get_text(), metadata={"source": pdf_filename}) for p in doc]

    splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=60)
    chunks = splitter.split_documents(raw_docs)

    vectorstore = FAISS.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

    prompt = ChatPromptTemplate.from_template(
        """You are a precise AI assistant.
Answer the question based STRICTLY on the context below.
If the context does not have the answer, state: "I do not have enough information in the provided context to answer that."

Context:
{context}

Question: {question}

Helpful Answer:"""
    )

    def format_docs(docs):
        return "\n\n".join([d.page_content.strip() for d in docs])

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain, retriever


# ═══════════════════════════════════════════════════════════════════════════
# 3. EVALUATION HARNESS
# ═══════════════════════════════════════════════════════════════════════════

def run_ragas_evaluation(test_suite, rag_chain, retriever):
    questions, answers, contexts = [], [], []

    print("\n" + "=" * 70)
    print(f"  RUNNING RAG INFERENCE ON {len(test_suite)} BENCHMARK CASES...")
    print("=" * 70)

    for i, item in enumerate(test_suite, 1):
        q = item["question"]
        retrieved_docs = retriever.invoke(q)
        ans = rag_chain.invoke(q)

        print(f"\n[Case #{i}]")
        print(f"  Question     : {q}")
        print(f"  Generated Ans: {ans}")

        questions.append(q)
        answers.append(ans)
        contexts.append([d.page_content.strip() for d in retrieved_docs])

    eval_dataset = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts,
    })

    print("\n" + "=" * 70)
    print("  EVALUATING VIA RAGAS METRICS (Faithfulness & Answer Relevancy)...")
    print("=" * 70)

    results = evaluate(
        dataset=eval_dataset,
        metrics=[faithfulness, answer_relevancy],
        llm=eval_llm,
        embeddings=eval_embeddings,
    )

    df = results.to_pandas()

    print("\n" + "=" * 70)
    print("                      RAGAS SCORE REPORT")
    print("=" * 70)

    metric_cols = [col for col in ["faithfulness", "answer_relevancy"] if col in df.columns]
    for m in metric_cols:
        score = float(df[m].mean())
        bar = "#" * int(score * 20) + "-" * (20 - int(score * 20))
        print(f"  {m.upper():<20} : {score:.4f} | [{bar}] ({score*100:.1f}%)")

    print("\n--- Per-Question Evaluation Table ---")
    cols_to_show = [c for c in ["user_input", "question"] if c in df.columns] + metric_cols
    print(df[cols_to_show].to_string(index=False))

    print("\n--- Diagnostic Insights for Students ---")
    avg_faith = float(df["faithfulness"].mean()) if "faithfulness" in df.columns else 1.0
    avg_rel = float(df["answer_relevancy"].mean()) if "answer_relevancy" in df.columns else 1.0

    if avg_faith < 0.7:
        print("  [!] Faithfulness is below 0.7: Hallucination risk detected.")
    else:
        print("  [OK] Faithfulness is high: Answers are strictly grounded in retrieved context.")

    if avg_rel < 0.7:
        print("  [!] Answer Relevancy is below 0.7: Answer is vague or off-topic.")
    else:
        print("  [OK] Answer Relevancy is high: Answers directly solve the prompt.")

    print("=" * 70 + "\n")
    return results


if __name__ == "__main__":
    print("=" * 70)
    print("      MODULE 12: RAG EVALUATION & BENCHMARKING (RAGAS)")
    print("=" * 70)
    print(f"  Base URL    : {BASE_URL}")
    print(f"  LLM Model   : {MODEL_NAME}")
    print(f"  Embed Model : {EMBED_MODEL}\n")

    rag_chain, retriever = build_evaluation_rag("ai_handbook.pdf")

    test_benchmark = [
        {"question": "What lab facilities and GPU hardware are available at the campus?"},
        {"question": "What are the 4 hands-on modules in the workshop syllabus?"},
    ]

    run_ragas_evaluation(test_benchmark, rag_chain, retriever)
