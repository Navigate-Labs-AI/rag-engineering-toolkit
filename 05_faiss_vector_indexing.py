"""
Module 05: Vector Databases & High-Speed Indexing (FAISS & Annoy)
Workshop Session: SRMIST Ramapuram - GenAI & RAG Workshop

What this script teaches:
  1. Why standard Python lists fail at scale for million-vector searches.
  2. FAISS (Facebook AI Similarity Search) Flat L2 index in RAM.
  3. Annoy (Approximate Nearest Neighbors Oh Yeah) Tree-based index.
  4. Search latency & distance comparison.
"""

import os
import sys
import time
import numpy as np
import faiss
from annoy import AnnoyIndex
from sentence_transformers import SentenceTransformer

# Fix Windows console UTF-8 output
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# ═══════════════════════════════════════════════════════════════════════════
# 1. KNOWLEDGE TEXTS & EMBEDDING
# ═══════════════════════════════════════════════════════════════════════════

documents = [
    "SRMIST Ramapuram Campus is accredited with NAAC A++ grade in Chennai.",
    "The AI & Data Science department offers state-of-the-art GPU computing labs.",
    "NavigateLabs AI partners with universities to deliver cutting-edge RAG infrastructure.",
    "Vector databases like FAISS enable sub-millisecond nearest neighbor search.",
    "Annoy uses random projection trees to perform approximate nearest neighbor queries.",
    "Pinecone is a managed cloud vector database for enterprise production workloads.",
    "Document chunking divides long files into manageable overlapping passages.",
    "Embeddings map discrete words and sentences into high-dimensional geometric spaces.",
    "Campus placements achieved marquee offers up to 45 LPA for computer science graduates.",
    "Retrieval-Augmented Generation eliminates hallucinations by grounding answers in verified facts."
]

if __name__ == "__main__":
    print("=" * 70)
    print("      MODULE 05: VECTOR DATABASE INDEXING (FAISS & ANNOY)")
    print("=" * 70)

    # 1. Generate Embeddings
    print("\n--- [Step 1] Generating 384-d Embeddings ---")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    doc_vectors = model.encode(documents).astype(np.float32)
    dim = doc_vectors.shape[1]
    print(f"  Indexed {len(documents)} documents (Dimension: {dim})")

    # 2. Build FAISS Index (IndexFlatL2 - Exact Euclidean Distance)
    print("\n--- [Step 2] Building FAISS Flat L2 Index ---")
    faiss_index = faiss.IndexFlatL2(dim)
    faiss_index.add(doc_vectors)
    print(f"  FAISS Index Total Vectors: {faiss_index.ntotal}")

    # 3. Build Annoy Index (10 Angular Trees)
    print("\n--- [Step 3] Building Annoy Tree-Based Index ---")
    annoy_index = AnnoyIndex(dim, "angular")
    for i, vec in enumerate(doc_vectors):
        annoy_index.add_item(i, vec)
    annoy_index.build(10)  # 10 trees
    print("  Annoy Index built with 10 random projection trees.")

    # 4. Search Query Comparison
    query = "How do vector databases perform fast similarity search?"
    print("\n" + "=" * 70)
    print(f"  QUERY: \"{query}\"")
    print("=" * 70)

    query_vec = model.encode([query]).astype(np.float32)

    # FAISS Search
    t0 = time.time()
    distances_faiss, indices_faiss = faiss_index.search(query_vec, k=3)
    faiss_time = (time.time() - t0) * 1000

    print(f"\n[FAISS Top 3 Results] (Search Time: {faiss_time:.3f} ms):")
    for rank, (idx, dist) in enumerate(zip(indices_faiss[0], distances_faiss[0]), 1):
        print(f"  #{rank} (L2 Distance: {dist:.4f}): \"{documents[idx]}\"")

    # Annoy Search
    t0 = time.time()
    indices_annoy, distances_annoy = annoy_index.get_nns_by_vector(query_vec[0], 3, include_distances=True)
    annoy_time = (time.time() - t0) * 1000

    print(f"\n[Annoy Top 3 Results] (Search Time: {annoy_time:.3f} ms):")
    for rank, (idx, dist) in enumerate(zip(indices_annoy, distances_annoy), 1):
        print(f"  #{rank} (Angular Dist: {dist:.4f}): \"{documents[idx]}\"")

    print("\n" + "=" * 70)
    print("  Module 05 completed successfully!")
    print("=" * 70)
