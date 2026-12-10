
import json
import faiss
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parents[2]

VECTOR_DIR = PROJECT_ROOT / "vector_store"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

model = SentenceTransformer(MODEL_NAME)


def semantic_search(query, config="config_A", top_k=5):

    index_path = VECTOR_DIR / f"{config}.faiss"

    metadata_path = VECTOR_DIR / f"{config}_metadata.json"

    index = faiss.read_index(str(index_path))

    with open(metadata_path, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    query_embedding = model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True
    ).astype(np.float32)

    scores, indices = index.search(query_embedding, top_k)

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        results.append({
            "text": chunks[idx]["text"],
            "metadata": chunks[idx]["metadata"],
            "score": float(score)
        })

    return results


if __name__ == "__main__":

    query = "What precautions should be taken when storing fresh vegetables?"

    results = semantic_search(query)

    for i, result in enumerate(results, 1):

        print(f"\nResult {i}")
        print("Score:", round(result["score"], 4))
        print("Source:", result["metadata"]["source"])
        print("Page:", result["metadata"]["page"])
        print("Text:", result["text"][:300])
