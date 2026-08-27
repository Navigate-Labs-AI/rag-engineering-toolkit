"""
Module 03: Text & Paragraph Vector Similarity Search
Workshop Session: SRMIST Ramapuram - GenAI & RAG Workshop

What this script teaches:
  1. Lexical Search (TF-IDF keyword matching) vs. Dense Semantic Vector Search.
  2. How Cosine Similarity and Euclidean Distance rank paragraphs.
  3. Why semantic search understands meaning even when exact words don't match.
"""

import os
import sys
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Fix Windows console UTF-8 output
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# ═══════════════════════════════════════════════════════════════════════════
# 1. SAMPLE KNOWLEDGE BASE PASSAGES
# ═══════════════════════════════════════════════════════════════════════════

corpus = [
    "SRMIST Ramapuram Campus in Chennai offers B.Tech programs in AI & Data Science and Computer Science.",
    "The Department of AI & Data Science has established high-performance computing labs with NVIDIA GPUs.",
    "Campus placements at SRMIST Ramapuram achieved a highest package of 45 LPA with top tech recruiters.",
    "Retrieval-Augmented Generation connects LLMs with external vector databases to prevent hallucinations.",
    "FAISS is an open-source vector library developed by Meta for high-speed similarity search in RAM.",
    "The students enjoy participating in hackathons, robotics competitions, and coding clubs on campus.",
]

if __name__ == "__main__":
    print("=" * 70)
    print("      MODULE 03: TEXT & PARAGRAPH VECTOR SIMILARITY SEARCH")
    print("=" * 70)

    # 1. Dense Semantic Search using Sentence Transformers
    print("\n--- [Step 1] Encoding Corpus with all-MiniLM-L6-v2 (384-dim) ---")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    corpus_embeddings = embedder.encode(corpus)
    print(f"  Encoded {len(corpus)} documents into matrix of shape: {corpus_embeddings.shape}")

    # 2. Test Queries
    queries = [
        "What are the placement records and highest salary package?",
        "How do we prevent AI hallucinations using external knowledge?",
        "What computing hardware and GPU facilities are in the AI department?",
    ]

    for q_idx, query in enumerate(queries, 1):
        print("\n" + "=" * 70)
        print(f"  QUERY #{q_idx}: \"{query}\"")
        print("=" * 70)

        # Dense Embedding Search
        query_vec = embedder.encode([query])
        scores = cosine_similarity(query_vec, corpus_embeddings)[0]
        ranked_indices = np.argsort(scores)[::-1]

        print("\n[Top 3 Semantic Matches via Cosine Similarity]:")
        for rank, idx in enumerate(ranked_indices[:3], 1):
            print(f"  Rank #{rank} (Similarity Score: {scores[idx]:.4f}):")
            print(f"    \"{corpus[idx]}\"")

    print("\n" + "=" * 70)
    print("  Module 03 completed successfully!")
    print("=" * 70)
