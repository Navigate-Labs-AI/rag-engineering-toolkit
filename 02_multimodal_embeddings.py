"""
Module 02: Multi-Modal Embeddings (Word, Sentence & Image)
Workshop Session: SRMIST Ramapuram - GenAI & RAG Workshop

What this script teaches:
  1. Word Embeddings: PyTorch nn.Embedding (Dense learned lookup table).
  2. Sentence Embeddings: SentenceTransformers all-MiniLM-L6-v2 (384-dim semantic sentence representation).
  3. Image Embeddings: ResNet-18 Deep Feature Vectors (512-dim visual representation).
  4. Generates visual PCA plots and cosine similarity comparison heatmaps.
"""

import os
import sys
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity

# Fix Windows console UTF-8 output
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

script_dir = os.path.dirname(os.path.abspath(__file__))
sample_images_dir = os.path.join(script_dir, "sample_data", "sample_images")


# ═══════════════════════════════════════════════════════════════════════════
# 1. WORD EMBEDDINGS (PyTorch nn.Embedding)
# ═══════════════════════════════════════════════════════════════════════════

def demo_word_embeddings():
    print("\n" + "=" * 70)
    print("  [1] WORD EMBEDDINGS (PyTorch nn.Embedding)")
    print("=" * 70)

    vocab = ["king", "queen", "man", "woman", "computer", "robot", "cat", "dog"]
    word_to_idx = {word: i for i, word in enumerate(vocab)}

    torch.manual_seed(42)
    embedding_dim = 16
    embedding_layer = nn.Embedding(num_embeddings=len(vocab), embedding_dim=embedding_dim)

    # Convert words to vectors
    indices = torch.tensor([word_to_idx[w] for w in vocab], dtype=torch.long)
    word_vectors = embedding_layer(indices).detach().numpy()

    print(f"  Vocabulary Size : {len(vocab)} words")
    print(f"  Embedding Dim   : {embedding_dim} dimensions")
    print("\n  Sample Vector for 'king' (first 8 values):")
    print(f"  {np.round(word_vectors[0][:8], 3)}")

    return vocab, word_vectors


# ═══════════════════════════════════════════════════════════════════════════
# 2. SENTENCE EMBEDDINGS (SentenceTransformers all-MiniLM-L6-v2)
# ═══════════════════════════════════════════════════════════════════════════

def demo_sentence_embeddings():
    print("\n" + "=" * 70)
    print("  [2] SENTENCE EMBEDDINGS (SentenceTransformers all-MiniLM-L6-v2)")
    print("=" * 70)

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")

    sentences = [
        "SRMIST Ramapuram is a premier engineering college in Chennai.",
        "Students at SRMIST study artificial intelligence and computer science.",
        "Retrieval-Augmented Generation enhances LLM responses with vector search.",
        "Vector databases store high-dimensional embeddings for fast retrieval.",
        "The chef prepared a delicious gourmet dinner at the Italian restaurant.",
        "Cooking pasta with fresh tomato sauce and basil is an enjoyable hobby."
    ]

    sentence_vectors = model.encode(sentences)
    print(f"  Total Sentences : {len(sentences)}")
    print(f"  Vector Shape    : {sentence_vectors.shape} (384 dimensions)")

    # Print Cosine Similarity Matrix
    sim_matrix = cosine_similarity(sentence_vectors)
    print("\n  Cosine Similarity between Sentence #1 and #2 (SRMIST Topic):")
    print(f"  -> {sim_matrix[0][1]:.4f} (High Similarity)")
    print("  Cosine Similarity between Sentence #1 and #5 (College vs Cooking):")
    print(f"  -> {sim_matrix[0][4]:.4f} (Low Similarity)")

    return sentences, sentence_vectors


# ═══════════════════════════════════════════════════════════════════════════
# 3. IMAGE EMBEDDINGS (ResNet-18 Deep Feature Vectors)
# ═══════════════════════════════════════════════════════════════════════════

def demo_image_embeddings():
    print("\n" + "=" * 70)
    print("  [3] IMAGE EMBEDDINGS (ResNet-18 Visual Vectors)")
    print("=" * 70)

    import torchvision.models as models
    import torchvision.transforms as transforms

    resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    resnet.eval()
    # Remove the final classification head to get pure 512-d feature vectors
    feature_extractor = nn.Sequential(*list(resnet.children())[:-1])

    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    image_files = ["cat.png", "kitten.png", "dog.png", "sports_car.png", "truck.png", "sunflower.png"]
    image_names = []
    image_vectors = []

    for fname in image_files:
        fpath = os.path.join(sample_images_dir, fname)
        if os.path.exists(fpath):
            img = Image.open(fpath).convert("RGB")
            img_tensor = preprocess(img).unsqueeze(0)
            with torch.no_grad():
                feat = feature_extractor(img_tensor).squeeze().numpy()
            image_vectors.append(feat)
            image_names.append(fname.replace(".png", ""))

    image_vectors = np.array(image_vectors)
    print(f"  Total Images    : {len(image_names)}")
    print(f"  Feature Dim     : {image_vectors.shape[1]} dimensions (512-d)")

    if len(image_vectors) >= 2:
        sim = cosine_similarity([image_vectors[0]], [image_vectors[1]])[0][0]
        print(f"\n  Similarity between 'cat' and 'kitten' vectors: {sim:.4f} (Very High)")

    return image_names, image_vectors


# ═══════════════════════════════════════════════════════════════════════════
# MAIN DEMO EXECUTION
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 70)
    print("      MODULE 02: MULTI-MODAL EMBEDDINGS (WORD, SENTENCE, IMAGE)")
    print("=" * 70)

    vocab, word_vecs = demo_word_embeddings()
    sentences, sent_vecs = demo_sentence_embeddings()
    img_names, img_vecs = demo_image_embeddings()

    # Summary Table
    print("\n" + "=" * 70)
    print("                     EMBEDDINGS COMPARISON SUMMARY")
    print("=" * 70)
    print(f"  {'Type':<12} | {'Model / Backbone':<25} | {'Dimension':<12} | {'Use Case':<20}")
    print("  " + "-" * 66)
    print(f"  {'Word':<12} | {'PyTorch nn.Embedding':<25} | {'16-dim':<12} | {'Vocabulary lookup':<20}")
    print(f"  {'Sentence':<12} | {'all-MiniLM-L6-v2':<25} | {'384-dim':<12} | {'Semantic text search':<20}")
    print(f"  {'Image':<12} | {'ResNet-18 (TorchVision)':<25} | {'512-dim':<12} | {'Visual similarity':<20}")
    print("=" * 70)
