
from src.retrieval.semantic_search import semantic_search
from src.retrieval.keyword_search import keyword_search


# ==========================================
# 1. RRF CONFIGURATION
# ==========================================

RRF_K = 60


# ==========================================
# 2. HYBRID RETRIEVAL
# ==========================================

def hybrid_search(
    query,
    config="config_A",
    top_k=5,
    candidate_k=20
):

    # Retrieve candidates from both systems
    semantic_results = semantic_search(
        query,
        config=config,
        top_k=candidate_k
    )

    keyword_results = keyword_search(
        query,
        config=config,
        top_k=candidate_k
    )

    # Store fused scores
    fused_scores = {}

    result_lookup = {}

    # ======================================
    # 3. SEMANTIC RANK CONTRIBUTION
    # ======================================

    for rank, result in enumerate(semantic_results, start=1):

        chunk_id = result["metadata"].get("chunk_id")

        # Chunk ID is stored at the chunk's top level.
        # Reconstruct a stable key from source/page/index.
        if not chunk_id:
            metadata = result["metadata"]
            chunk_id = (
                f"{metadata['source']}_"
                f"{metadata['page']}_"
                f"{metadata['chunk_index']}"
            )

        fused_scores[chunk_id] = (
            fused_scores.get(chunk_id, 0)
            + 1 / (RRF_K + rank)
        )

        result_lookup[chunk_id] = result

    # ======================================
    # 4. KEYWORD RANK CONTRIBUTION
    # ======================================

    for rank, result in enumerate(keyword_results, start=1):

        metadata = result["metadata"]

        chunk_id = (
            f"{metadata['source']}_"
            f"{metadata['page']}_"
            f"{metadata['chunk_index']}"
        )

        fused_scores[chunk_id] = (
            fused_scores.get(chunk_id, 0)
            + 1 / (RRF_K + rank)
        )

        result_lookup[chunk_id] = result

    # ======================================
    # 5. RANK FUSED RESULTS
    # ======================================

    ranked_chunks = sorted(
        fused_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    final_results = []

    for chunk_id, score in ranked_chunks[:top_k]:

        result = result_lookup[chunk_id].copy()

        result["rrf_score"] = score

        final_results.append(result)

    return final_results


# ==========================================
# 6. TEST HYBRID RETRIEVAL
# ==========================================

if __name__ == "__main__":

    query = "What precautions should be taken when storing fresh vegetables?"

    results = hybrid_search(
        query,
        config="config_A",
        top_k=5
    )

    print("\n========== HYBRID RETRIEVAL RESULTS ==========")

    for i, result in enumerate(results, 1):

        print(f"\nResult {i}")

        print("RRF Score:", round(result["rrf_score"], 5))

        print("Source:", result["metadata"]["source"])

        print("Page:", result["metadata"]["page"])

        print("Text:", result["text"][:300])
