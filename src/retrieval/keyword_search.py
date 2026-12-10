
import json
import re

from pathlib import Path
from rank_bm25 import BM25Okapi


# ==========================================
# 1. CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHUNK_DIR = PROJECT_ROOT / "data" / "processed" / "chunks"

CONFIG = "config_A"


# ==========================================
# 2. TEXT TOKENIZATION
# ==========================================

def tokenize(text):

    return re.findall(
        r"\b[a-zA-Z0-9]+\b",
        text.lower()
    )


# ==========================================
# 3. LOAD CHUNKS AND BUILD BM25
# ==========================================

def build_bm25(config="config_A"):

    chunk_path = CHUNK_DIR / f"{config}_chunks.json"

    with open(chunk_path, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    tokenized_corpus = [
        tokenize(chunk["text"])
        for chunk in chunks
    ]

    bm25 = BM25Okapi(tokenized_corpus)

    return bm25, chunks


# ==========================================
# 4. KEYWORD SEARCH
# ==========================================

def keyword_search(query, config="config_A", top_k=5):

    bm25, chunks = build_bm25(config)

    query_tokens = tokenize(query)

    scores = bm25.get_scores(query_tokens)

    # Retrieve highest scoring chunks
    top_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )[:top_k]

    results = []

    for idx in top_indices:

        if scores[idx] <= 0:
            continue

        results.append({
            "text": chunks[idx]["text"],
            "metadata": chunks[idx]["metadata"],
            "score": float(scores[idx])
        })

    return results


# ==========================================
# 5. TEST BM25
# ==========================================

if __name__ == "__main__":

    query = "What precautions should be taken when storing fresh vegetables?"

    results = keyword_search(
        query,
        config=CONFIG,
        top_k=5
    )

    print("\n========== BM25 RESULTS ==========")

    for i, result in enumerate(results, 1):

        print(f"\nResult {i}")

        print("BM25 Score:", round(result["score"], 4))

        print("Source:", result["metadata"]["source"])

        print("Page:", result["metadata"]["page"])

        print("Text:", result["text"][:300])
