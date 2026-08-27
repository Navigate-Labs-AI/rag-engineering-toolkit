"""
Module 10: Advanced RAG - Query Expansion & Multi-Query Generation
Workshop Session: SRMIST Ramapuram - GenAI & RAG Workshop

What this script teaches:
  1. The vocabulary mismatch problem in vector search.
  2. How LLMs expand a single user query into multiple diverse, semantically rich variations.
  3. Parallel multi-query retrieval for higher search recall.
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
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

# ═══════════════════════════════════════════════════════════════════════════
# 1. CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════

load_dotenv()

BASE_URL = os.getenv("NEXUSAI_API_BASE", os.getenv("OPENAI_API_BASE", "https://apidev.navigatelabsai.com/v1"))
API_KEY = os.getenv("NEXUSAI_API_KEY", os.getenv("OPENAI_API_KEY", ""))
MODEL_NAME = "gpt-4.1-nano"


class QueryExpander:
    """Generates paraphrased and expanded query variations for high-recall RAG retrieval."""

    def __init__(self, model_name=MODEL_NAME, base_url=BASE_URL, api_key=API_KEY):
        if not api_key:
            print("\n[!] Error: NEXUSAI_API_KEY is not set.")
            print("    Please copy .env.example to .env and configure your NEXUSAI_API_KEY.")
            sys.exit(1)

        self.llm = ChatOpenAI(
            model=model_name,
            base_url=base_url,
            api_key=api_key,
            temperature=0.7,
        )

        self.prompt = ChatPromptTemplate.from_messages([
            ("system", (
                "You are an expert AI search engineer performing Multi-Query Expansion for a vector database.\n"
                "Generate 4 diverse, semantically equivalent search queries for the user's question.\n"
                "Include domain synonyms, technical keywords, and alternative question structures.\n"
                "Format: Return ONLY the 4 numbered queries, one per line (e.g. 1. ... 2. ... 3. ... 4. ...)."
            )),
            ("human", "Original Question: {question}")
        ])

        self.chain = self.prompt | self.llm | StrOutputParser()

    def expand_query(self, question: str) -> list[str]:
        raw_output = self.chain.invoke({"question": question})
        lines = [line.strip() for line in raw_output.split("\n") if line.strip()]
        variations = []
        for line in lines:
            clean = line.lstrip("0123456789.-) *").strip()
            if clean:
                variations.append(clean)
        return variations if variations else [question]


if __name__ == "__main__":
    print("=" * 70)
    print("      MODULE 10: ADVANCED RAG - MULTI-QUERY EXPANSION")
    print("=" * 70)
    print(f"  Base URL  : {BASE_URL}")
    print(f"  LLM Model : {MODEL_NAME}\n")

    expander = QueryExpander()

    sample_questions = [
        "How to implement RAG with vector databases?",
        "What computing lab facilities are available at SRMIST Ramapuram?",
        "What are the best chunking strategies for long technical PDFs?",
    ]

    for idx, q in enumerate(sample_questions, 1):
        print(f"--- Example #{idx} ---")
        print(f"Original Question : \"{q}\"")
        print("Generated Search Variations:")
        variations = expander.expand_query(q)
        for i, var in enumerate(variations, 1):
            print(f"  [{i}] {var}")
        print()

    print("=" * 70)
    print("  Module 10 completed successfully!")
    print("=" * 70)
