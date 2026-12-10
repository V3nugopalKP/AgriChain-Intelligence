
import sys
import time
import pandas as pd

from pathlib import Path

from src.retrieval.semantic_search import semantic_search
from src.retrieval.keyword_search import keyword_search
from src.retrieval.hybrid_search import hybrid_search
from src.retrieval.reranker import retrieve_and_rerank


# =====================================================
# CONFIGURATION
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

BENCHMARK_FILE = PROJECT_ROOT / "evaluation" / "benchmark_questions.csv"

OUTPUT_DIR = PROJECT_ROOT / "evaluation" / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TOP_K = 5
CANDIDATE_K = 20

CONFIGURATIONS = ["config_A", "config_B"]

# Start with questions having explicit expected source labels.
EVALUATION_CATEGORIES = [
    "direct_factual",
    "multi_document"
]


# =====================================================
# RETRIEVAL METHODS
# =====================================================

def run_semantic(query, config):

    return semantic_search(
        query,
        config=config,
        top_k=TOP_K
    )


def run_keyword(query, config):

    return keyword_search(
        query,
        config=config,
        top_k=TOP_K
    )


def run_hybrid(query, config):

    return hybrid_search(
        query,
        config=config,
        top_k=TOP_K,
        candidate_k=CANDIDATE_K
    )


def run_reranked(query, config):

    return retrieve_and_rerank(
        query=query,
        config=config,
        candidate_k=CANDIDATE_K,
        top_k=TOP_K
    )


RETRIEVAL_METHODS = {
    "Semantic": run_semantic,
    "BM25": run_keyword,
    "Hybrid": run_hybrid,
    "Hybrid_Reranked": run_reranked
}


# =====================================================
# SOURCE NORMALIZATION
# =====================================================

def normalize_source(source):

    return Path(str(source)).name.strip().lower()


def get_expected_sources(source_string):

    if pd.isna(source_string) or not str(source_string).strip():
        return set()

    return {
        normalize_source(source)
        for source in str(source_string).split(";")
        if source.strip()
    }


def get_retrieved_sources(results):

    return [
        normalize_source(result["metadata"]["source"])
        for result in results
    ]


# =====================================================
# PRECISION@K AND RECALL@K
# =====================================================

def calculate_metrics(results, expected_sources):

    retrieved_sources = get_retrieved_sources(results)

    # Count unique documents in ranking order
    unique_retrieved = list(dict.fromkeys(retrieved_sources))

    # Consider only the first K unique documents
    retrieved_at_k = unique_retrieved[:TOP_K]

    relevant_retrieved = (
        set(retrieved_at_k) & expected_sources
    )

    precision = len(relevant_retrieved) / TOP_K

    recall = (
        len(relevant_retrieved) / len(expected_sources)
        if expected_sources else 0.0
    )

    return precision, recall, retrieved_at_k


# =====================================================
# LOAD BENCHMARK DATASET
# =====================================================

def load_benchmark():

    if not BENCHMARK_FILE.exists():
        raise FileNotFoundError(
            f"Benchmark file not found: {BENCHMARK_FILE}"
        )

    df = pd.read_csv(BENCHMARK_FILE)

    required_columns = {
        "question_id",
        "category",
        "question",
        "expected_sources"
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing benchmark columns: {missing}"
        )

    # Select factual and multi-document questions
    df = df[
        df["category"].isin(EVALUATION_CATEGORIES)
    ].copy()

    # Exclude questions without source labels
    df = df[
        df["expected_sources"].notna()
        & (df["expected_sources"].astype(str).str.strip() != "")
    ]

    if df.empty:
        raise ValueError(
            "No eligible benchmark questions found."
        )

    return df


# =====================================================
# RUN RETRIEVAL EVALUATION
# =====================================================

def evaluate_retrieval():

    benchmark_df = load_benchmark()

    all_results = []

    total_experiments = (
        len(benchmark_df)
        * len(CONFIGURATIONS)
        * len(RETRIEVAL_METHODS)
    )

    experiment_count = 0

    print("\n" + "=" * 65)
    print("AGR​​ICHAIN INTELLIGENCE - RETRIEVAL EVALUATION")
    print("=" * 65)

    print("Questions:", len(benchmark_df))
    print("Configurations:", CONFIGURATIONS)
    print("Retrieval methods:", list(RETRIEVAL_METHODS.keys()))
    print("Total experiments:", total_experiments)

    # ================================================
    # CONFIGURATION LOOP
    # ================================================

    for config in CONFIGURATIONS:

        print(f"\n\n========== {config} ==========")

        # ============================================
        # QUESTION LOOP
        # ============================================

        for _, row in benchmark_df.iterrows():

            question_id = row["question_id"]
            query = row["question"]

            expected_sources = get_expected_sources(
                row["expected_sources"]
            )

            # ========================================
            # RETRIEVAL METHOD LOOP
            # ========================================

            for method_name, method_function in RETRIEVAL_METHODS.items():

                experiment_count += 1

                start_time = time.perf_counter()

                try:

                    retrieved_results = method_function(
                        query,
                        config
                    )

                    latency = (
                        time.perf_counter() - start_time
                    )

                    precision, recall, retrieved_sources = (
                        calculate_metrics(
                            retrieved_results,
                            expected_sources
                        )
                    )

                    status = "success"

                except Exception as error:

                    latency = (
                        time.perf_counter() - start_time
                    )

                    precision = 0.0
                    recall = 0.0
                    retrieved_sources = []

                    status = f"error: {str(error)}"

                # ====================================
                # STORE EXPERIMENT RESULT
                # ====================================

                result_record = {

                    "question_id": question_id,

                    "category": row["category"],

                    "question": query,

                    "configuration": config,

                    "retrieval_method": method_name,

                    "precision_at_5": precision,

                    "recall_at_5": recall,

                    "latency_seconds": latency,

                    "expected_sources": ";".join(
                        sorted(expected_sources)
                    ),

                    "retrieved_sources": ";".join(
                        retrieved_sources
                    ),

                    "status": status

                }

                all_results.append(result_record)

                print(
                    f"[{experiment_count}/{total_experiments}] "
                    f"{config} | {question_id} | {method_name} "
                    f"| P@5: {precision:.3f} "
                    f"| R@5: {recall:.3f} "
                    f"| Time: {latency:.2f}s"
                )

    # =================================================
    # SAVE DETAILED RESULTS
    # =================================================

    results_df = pd.DataFrame(all_results)

    detailed_file = (
        OUTPUT_DIR / "retrieval_detailed_results.csv"
    )

    results_df.to_csv(
        detailed_file,
        index=False
    )

    # =================================================
    # GENERATE SUMMARY
    # =================================================

    successful_results = results_df[
        results_df["status"] == "success"
    ]

    summary_df = (
        successful_results
        .groupby(
            ["configuration", "retrieval_method"]
        )
        .agg(
            mean_precision_at_5=(
                "precision_at_5", "mean"
            ),

            mean_recall_at_5=(
                "recall_at_5", "mean"
            ),

            average_latency_seconds=(
                "latency_seconds", "mean"
            ),

            evaluated_questions=(
                "question_id", "count"
            )
        )
        .reset_index()
    )

    summary_df[
        [
            "mean_precision_at_5",
            "mean_recall_at_5"
        ]
    ] = summary_df[
        [
            "mean_precision_at_5",
            "mean_recall_at_5"
        ]
    ].round(4)

    summary_df["average_latency_seconds"] = (
        summary_df["average_latency_seconds"].round(4)
    )

    summary_file = (
        OUTPUT_DIR / "retrieval_summary.csv"
    )

    summary_df.to_csv(
        summary_file,
        index=False
    )

    # =================================================
    # DISPLAY SUMMARY
    # =================================================

    print("\n" + "=" * 65)
    print("RETRIEVAL EVALUATION SUMMARY")
    print("=" * 65)

    print(summary_df.to_string(index=False))

    print("\nDetailed results saved to:")
    print(detailed_file)

    print("\nSummary saved to:")
    print(summary_file)

    failed_count = (
        results_df["status"] != "success"
    ).sum()

    print("\nFailed experiments:", failed_count)

    print("\nEvaluation completed!")


# =====================================================
# MAIN
# =====================================================

if __name__ == "__main__":

    evaluate_retrieval()
