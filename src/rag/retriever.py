import os
import json
from embedder import get_cloud_embedding


def load_vector_store(store_path="src/rag/data/store.json"):
    with open(store_path, "r", encoding="utf-8") as f:
        return json.load(f)


def search_policy(query, vectors, chunks, top_k=1):
    print(f"\nSearching policy for: '{query}'")
    query_vector = get_cloud_embedding(query)

    # Calculate L2 distance (Euclidean) purely in Python
    distances = []
    for vec in vectors:
        dist = sum((a - b) ** 2 for a, b in zip(query_vector, vec))
        distances.append(dist)

    # Get indices of the smallest distances
    best_indices = sorted(range(len(distances)), key=lambda k: distances[k])[:top_k]

    results = []
    for i, idx in enumerate(best_indices):
        results.append(chunks[idx])
        print(f"Match {i+1} (Distance: {distances[idx]:.4f}): {chunks[idx][:75]}...")

    return results
