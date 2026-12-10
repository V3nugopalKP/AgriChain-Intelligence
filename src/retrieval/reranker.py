
from sentence_transformers import CrossEncoder

from src.retrieval.hybrid_search import hybrid_search


# ==========================================
# 1. LOAD CROSS-ENCODER
# ==========================================

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

print("Loading Cross-Encoder model...")

reranker = CrossEncoder(MODEL_NAME)

print("Cross-Encoder loaded successfully!")


# ==========================================
# 2. RERANK RETRIEVED DOCUMENTS
# ==========================================

def rerank_results(query, results, top_k=5):

    if not results:
        return []

    # Create query-passage pairs
    pairs = [
        (query, result["text"])
        for result in results
    ]

    # Calculate relevance scores
    scores = reranker.predict(
        pairs,
        show_progress_bar=False
    )

    # Attach scores
    reranked_results = []

    for result, score in zip(results, scores):

        updated_result = result.copy()

        updated_result["rerank_score"] = float(score)

        reranked_results.append(updated_result)

    # Sort by Cross-Encoder score
    reranked_results.sort(
        key=lambda x: x["rerank_score"],
        reverse=True
    )

    return reranked_results[:top_k]


# ==========================================
# 3. COMPLETE RETRIEVAL PIPELINE
# ==========================================

def retrieve_and_rerank(
    query,
    config="config_A",
    candidate_k=20,
    top_k=5
):

    # First retrieve candidates using hybrid search
    candidates = hybrid_search(
        query=query,
        config=config,
        top_k=candidate_k
    )

    # Then rerank candidates
    final_results = rerank_results(
        query=query,
        results=candidates,
        top_k=top_k
    )

    return final_results


# ==========================================
# 4. TEST RERANKING
# ==========================================

if __name__ == "__main__":

    query = "What precautions should be taken when storing fresh vegetables?"

    results = retrieve_and_rerank(
        query=query,
        config="config_A",
        candidate_k=20,
        top_k=5
    )

    print("\n========== RERANKED RESULTS ==========")

    for i, result in enumerate(results, 1):

        print(f"\nResult {i}")

        print(
            "Rerank Score:",
            round(result["rerank_score"], 4)
        )

        print("Source:", result["metadata"]["source"])

        print("Page:", result["metadata"]["page"])

        print("Text:", result["text"][:300])
