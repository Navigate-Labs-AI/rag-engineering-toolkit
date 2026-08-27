"""
Module 01: Word Embeddings & 2D Vector Geometry
Workshop Session: SRMIST Ramapuram - GenAI & RAG Workshop

What this script teaches:
  1. What is an embedding? Mapping discrete words to continuous dense vectors.
  2. Semantic clustering in vector space (Royalty, People, Animals, Tech, Nature).
  3. Cosine Similarity measurement.
  4. Vector arithmetic analogies: King - Man + Woman ≈ Queen.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity

# Fix Windows console UTF-8 output
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# ═══════════════════════════════════════════════════════════════════════════
# 1. 2D TOY WORD EMBEDDINGS (X = Royalty/Power, Y = Technology/Nature)
# ═══════════════════════════════════════════════════════════════════════════

word_embeddings = {
    # Royalty / Authority
    "king": np.array([0.90, 0.10]),
    "queen": np.array([0.85, 0.20]),
    "prince": np.array([0.75, 0.15]),
    "princess": np.array([0.70, 0.25]),

    # People / General
    "man": np.array([0.30, 0.05]),
    "woman": np.array([0.25, 0.15]),
    "boy": np.array([0.20, 0.08]),
    "girl": np.array([0.15, 0.18]),

    # Animals
    "lion": np.array([0.55, -0.65]),
    "tiger": np.array([0.50, -0.70]),
    "cat": np.array([0.15, -0.60]),
    "dog": np.array([0.20, -0.55]),

    # Technology & AI
    "computer": np.array([-0.70, 0.85]),
    "software": np.array([-0.65, 0.80]),
    "robot": np.array([-0.60, 0.75]),
    "algorithm": np.array([-0.75, 0.90]),

    # Nature
    "forest": np.array([-0.80, -0.70]),
    "tree": np.array([-0.75, -0.65]),
    "river": np.array([-0.85, -0.60]),
    "mountain": np.array([-0.90, -0.75]),
}

word_categories = {
    "king": "Royalty", "queen": "Royalty", "prince": "Royalty", "princess": "Royalty",
    "man": "People", "woman": "People", "boy": "People", "girl": "People",
    "lion": "Animals", "tiger": "Animals", "cat": "Animals", "dog": "Animals",
    "computer": "Technology", "software": "Technology", "robot": "Technology", "algorithm": "Technology",
    "forest": "Nature", "tree": "Nature", "river": "Nature", "mountain": "Nature",
}

category_colors = {
    "Royalty": "#E63946", "People": "#F4A261", "Animals": "#2A9D8F",
    "Technology": "#457B9D", "Nature": "#1D3557"
}

def calculate_cosine_similarity(vec1, vec2):
    """Compute cosine similarity between two 1D vectors."""
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    return dot_product / (norm1 * norm2)


if __name__ == "__main__":
    print("=" * 70)
    print("      MODULE 01: 2D WORD EMBEDDINGS & VECTOR MATH")
    print("=" * 70)

    # 1. Print Embedding Vector Values
    print("\n--- 2D Vector Coordinates ---")
    for word, vec in word_embeddings.items():
        cat = word_categories[word]
        print(f"  {word:<12} [{cat:<10}] : [{vec[0]:>6.2f}, {vec[1]:>6.2f}]")

    # 2. Vector Analogy: King - Man + Woman ≈ Queen
    print("\n--- Famous Vector Analogy: King - Man + Woman ≈ Queen ---")
    king_vec = word_embeddings["king"]
    man_vec = word_embeddings["man"]
    woman_vec = word_embeddings["woman"]
    analogy_result = king_vec - man_vec + woman_vec

    print(f"  Vector('king')   = {king_vec}")
    print(f"- Vector('man')    = {man_vec}")
    print(f"+ Vector('woman')  = {woman_vec}")
    print(f"= Result Vector    = [{analogy_result[0]:.2f}, {analogy_result[1]:.2f}]")

    print("\nClosest words to analogy vector:")
    for word, vec in word_embeddings.items():
        sim = calculate_cosine_similarity(analogy_result, vec)
        print(f"  Similarity with '{word}': {sim:.4f}")

    # 3. Save Visualization
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(script_dir, "01_word_embeddings_viz.png")

    fig, ax = plt.subplots(figsize=(10, 8))
    for word, vec in word_embeddings.items():
        cat = word_categories[word]
        color = category_colors[cat]
        ax.scatter(vec[0], vec[1], color=color, s=150, alpha=0.8)
        ax.annotate(word, (vec[0] + 0.02, vec[1] + 0.02), fontsize=11, fontweight="bold")

    ax.axhline(0, color="grey", linestyle="--", linewidth=0.8)
    ax.axvline(0, color="grey", linestyle="--", linewidth=0.8)
    ax.set_title("2D Word Embedding Semantic Space (SRMIST Workshop)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Dimension 1 (Royalty / Power)", fontsize=11)
    ax.set_ylabel("Dimension 2 (Tech vs Nature)", fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"\n[Saved Plot]: {output_path}")

    print("=" * 70)
    print("  Module 01 completed successfully!")
    print("=" * 70)
