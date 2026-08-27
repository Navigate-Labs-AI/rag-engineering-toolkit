"""
Module 06: Managed Cloud Vector Databases (Pinecone)
Workshop Session: SRMIST Ramapuram - GenAI & RAG Workshop

What this script teaches:
  1. Difference between In-Memory Vector DBs (FAISS) vs. Managed Cloud Vector DBs (Pinecone).
  2. How to initialize Pinecone Client, create a Serverless Index, and upsert vectors.
  3. Querying Pinecone with metadata filtering.
"""

import os
import sys
from dotenv import load_dotenv

# Fix Windows console UTF-8 output
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "")
INDEX_NAME = "srmist-rag-demo"
DIMENSION = 384  # MiniLM dimension (or 1536 for OpenAI)

if __name__ == "__main__":
    print("=" * 70)
    print("      MODULE 06: MANAGED CLOUD VECTOR DATABASE (PINECONE)")
    print("=" * 70)

    print("\n--- Why Use a Cloud Vector Database like Pinecone? ---")
    print("  1. Persistence      : Vectors survive restarts without reloading raw files.")
    print("  2. Scalability      : Handles billions of vectors with automatic sharding.")
    print("  3. Metadata Filters : Filter by department, date, student_id, etc. during search.")
    print("  4. High Availability: Multi-region low latency serverless deployment.\n")

    if not PINECONE_API_KEY:
        print("[!] Note: No PINECONE_API_KEY set in .env.")
        print("    Displaying Pinecone setup & integration code structure for students:\n")

        print("""```python
from pinecone import Pinecone, ServerlessSpec

# 1. Initialize Pinecone Client
pc = Pinecone(api_key="your-pinecone-api-key")

# 2. Create Serverless Index (AWS us-east-1)
if INDEX_NAME not in pc.list_indexes().names():
    pc.create_index(
        name=INDEX_NAME,
        dimension=1536,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

# 3. Connect to Index
index = pc.Index(INDEX_NAME)

# 4. Upsert Vectors with Rich Metadata
vectors_to_insert = [
    {
        "id": "doc_1",
        "values": [0.12, -0.45, 0.88, ...],
        "metadata": {"source": "srmist_info.docx", "dept": "AI & DS", "year": 2026}
    }
]
index.upsert(vectors=vectors_to_insert)

# 5. Query with Metadata Filtering
results = index.query(
    vector=query_vector,
    top_k=3,
    filter={"dept": {"$eq": "AI & DS"}},
    include_metadata=True
)
```""")
    else:
        try:
            from pinecone import Pinecone, ServerlessSpec
            pc = Pinecone(api_key=PINECONE_API_KEY)
            print("  Successfully connected to Pinecone cloud!")
            indexes = pc.list_indexes().names()
            print(f"  Existing Indexes: {indexes}")
        except Exception as e:
            print(f"  [!] Pinecone connection error: {e}")

    print("\n" + "=" * 70)
    print("  Module 06 completed successfully!")
    print("=" * 70)
