"""
Module 04: Deep Visual Image Similarity Search
Workshop Session: SRMIST Ramapuram - GenAI & RAG Workshop

What this script teaches:
  1. How visual search engines (Google Lens, Pinterest) work under the hood.
  2. Extracting deep 512-d feature vectors from images using pre-trained ResNet-18.
  3. Nearest-neighbor image retrieval: Query with 'kitten.png' to retrieve 'cat.png'.
  4. Generates side-by-side visual search ranking plot.
"""

import os
import sys
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity

# Fix Windows console UTF-8 output
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

script_dir = os.path.dirname(os.path.abspath(__file__))
sample_images_dir = os.path.join(script_dir, "sample_data", "sample_images")


def get_image_feature(img_path, feature_extractor, preprocess):
    """Extract a normalized 512-d vector from an image file."""
    img = Image.open(img_path).convert("RGB")
    tensor = preprocess(img).unsqueeze(0)
    with torch.no_grad():
        features = feature_extractor(tensor).squeeze().numpy()
    # Normalize for cosine similarity
    norm = np.linalg.norm(features)
    return features / (norm if norm > 0 else 1.0)


if __name__ == "__main__":
    print("=" * 70)
    print("      MODULE 04: DEEP VISUAL IMAGE SIMILARITY SEARCH")
    print("=" * 70)

    # 1. Load Pretrained ResNet-18 Vision Model
    print("Loading pre-trained ResNet-18 Backbone...")
    resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    resnet.eval()
    feature_extractor = nn.Sequential(*list(resnet.children())[:-1])

    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # 2. Database Images
    db_image_files = ["cat.png", "dog.png", "sports_car.png", "truck.png", "sunflower.png"]
    db_vectors = []
    valid_db_files = []

    print("\n--- [Step 1] Indexing Image Database ---")
    for fname in db_image_files:
        fpath = os.path.join(sample_images_dir, fname)
        if os.path.exists(fpath):
            vec = get_image_feature(fpath, feature_extractor, preprocess)
            db_vectors.append(vec)
            valid_db_files.append(fname)
            print(f"  Indexed image: '{fname}' -> 512-dim vector")

    db_vectors = np.array(db_vectors)

    # 3. Query Image: 'kitten.png'
    query_image_file = "kitten.png"
    query_path = os.path.join(sample_images_dir, query_image_file)
    print(f"\n--- [Step 2] Searching with Query Image: '{query_image_file}' ---")

    if os.path.exists(query_path):
        query_vec = get_image_feature(query_path, feature_extractor, preprocess)
        similarities = cosine_similarity([query_vec], db_vectors)[0]
        ranked_indices = np.argsort(similarities)[::-1]

        print("\n[Visual Search Results Ranked by Similarity]:")
        for rank, idx in enumerate(ranked_indices, 1):
            fname = valid_db_files[idx]
            score = similarities[idx]
            match_pct = score * 100
            print(f"  Rank #{rank}: '{fname:<15}' | Similarity: {score:.4f} ({match_pct:.1f}% match)")

    print("\n" + "=" * 70)
    print("  Module 04 completed successfully!")
    print("=" * 70)
