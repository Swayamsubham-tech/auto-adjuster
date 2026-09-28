import os
import json
from embedder import process_policy_document, get_cloud_embedding


def create_vector_store(chunks, store_path="src/rag/data/store.json"):
    print(f"Creating pure Python vector store for {len(chunks)} chunks...")
    vectors = []
    for i, chunk in enumerate(chunks):
        print(f"Embedding chunk {i+1}/{len(chunks)}...")
        vectors.append(get_cloud_embedding(chunk))

    with open(store_path, "w", encoding="utf-8") as f:
        json.dump(vectors, f)
    print(f"Successfully saved vector store to {store_path}")


if __name__ == "__main__":
    sample_file = "src/rag/data/policy_CLM-TEST-001.txt"
    if os.path.exists(sample_file):
        create_vector_store(process_policy_document(sample_file))
