
import json
import re
import time
import requests
import pandas as pd

from pathlib import Path

from src.retrieval.semantic_search import semantic_search
from src.generation.answer_generator import generate_answer


# =====================================================
# CONFIGURATION
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

BENCHMARK_FILE = (
    PROJECT_ROOT / "evaluation" / "benchmark_questions.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "evaluation" / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "qwen2.5:3b"

OLLAMA_URL = "http://localhost:11434/api/generate"

CONFIG = "config_B"

TOP_K = 5

EVALUATION_CATEGORIES = [
    "direct_factual",
    "multi_document"
]


# =====================================================
# 1. LOAD BENCHMARK QUESTIONS
# =====================================================

def load_benchmark():

    df = pd.read_csv(BENCHMARK_FILE)

    df = df[
        df["category"].isin(EVALUATION_CATEGORIES)
    ].copy()

    df = df[
        df["expected_sources"].notna()
        & (df["expected_sources"].astype(str).str.strip() != "")
    ]

    return df


# =====================================================
# 2. BUILD RETRIEVED CONTEXT
# =====================================================

def build_context(results):

    context = ""

    for i, result in enumerate(results, start=1):

        metadata = result.get("metadata", {})

        context += f"""
[Document {i}]
Source: {metadata.get("source", "Unknown")}
Page: {metadata.get("page", "Unknown")}
Content: {result.get("text", "")}

"""

    return context


# =====================================================
# 3. LLM-AS-A-JUDGE
# =====================================================

def evaluate_with_judge(
    question,
    answer,
    context,
    expected_keywords
):

    prompt = f"""
You are an independent evaluator assessing a
Retrieval-Augmented Generation system.

Evaluate the generated answer using the question
and retrieved document context.

QUESTION:
{question}

EXPECTED REFERENCE KEYWORDS:
{expected_keywords}

RETRIEVED DOCUMENT CONTEXT:
{context}

GENERATED ANSWER:
{answer}

Evaluate the answer using these criteria.

1. Correctness:
Does the answer accurately address the question?

2. Faithfulness:
Are the factual claims supported by the retrieved context?
Penalize unsupported or invented claims.

Give each criterion a score from 1 to 5.

Scoring:
1 = Very poor
2 = Poor
3 = Partially satisfactory
4 = Good
5 = Excellent

Return ONLY valid JSON in this format:

{{
    "correctness": 4,
    "faithfulness": 5,
    "reason": "Brief explanation"
}}

Do not award a high score merely because the answer
contains the expected keywords.
"""

    response = requests.post(

        OLLAMA_URL,

        json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0
            }
        },

        timeout=(10, 180)

    )

    response.raise_for_status()

    raw_response = response.json().get("response", "")

    try:
        result = json.loads(raw_response)

        correctness = float(result["correctness"])
        faithfulness = float(result["faithfulness"])

        # Validate judge scores
        if not (1 <= correctness <= 5):
            raise ValueError("Invalid correctness score")

        if not (1 <= faithfulness <= 5):
            raise ValueError("Invalid faithfulness score")

        return {
            "correctness": correctness,
            "faithfulness": faithfulness,
            "judge_reason": result.get("reason", "")
        }

    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:

        raise ValueError(
            f"Invalid LLM judge response: {raw_response}"
        ) from e


# =====================================================
# 4. CITATION ACCURACY
# =====================================================


def extract_citations(answer):

    citations = []

    pattern = (
        r"(?:Source:\s*)?"
        r"([A-Za-z0-9_. -]+\.pdf)"
        r"\s*[,;]?\s*"
        r"(?:Page|p\.?)\s*:?\s*(\d+)"
    )

    matches = re.findall(
        pattern,
        answer,
        flags=re.IGNORECASE
    )

    for source, page in matches:

        citations.append({
            "source": Path(source.strip()).name.lower(),
            "page": int(page)
        })

    return citations



def calculate_citation_accuracy(answer, retrieved_results):

    citations = extract_citations(answer)

    if not citations:
        return 0.0

    valid_citations = set()

    for result in retrieved_results:

        metadata = result.get("metadata", {})

        valid_citations.add((
            Path(metadata.get("source", "")).name.lower(),
            int(metadata.get("page", -1))
        ))

    correct_count = 0

    for citation in citations:

        citation_pair = (
            citation["source"],
            citation["page"]
        )

        if citation_pair in valid_citations:
            correct_count += 1

    return correct_count / len(citations)


# =====================================================
# 5. RUN ANSWER EVALUATION
# =====================================================

def evaluate_answers():

    benchmark_df = load_benchmark()

    results_list = []

    print("\n" + "=" * 65)
    print("AGR​​ICHAIN - ANSWER QUALITY EVALUATION")
    print("=" * 65)

    print("Questions:", len(benchmark_df))
    print("Configuration:", CONFIG)
    print("Retrieval method: Semantic Search")
    print("LLM:", MODEL_NAME)

    for index, row in benchmark_df.iterrows():

        question_id = row["question_id"]
        question = row["question"]

        print("\n" + "-" * 65)
        print(f"Evaluating {question_id}: {question}")

        try:

            # ----------------------------------------
            # STEP 1: RETRIEVE DOCUMENTS
            # ----------------------------------------

            retrieval_start = time.perf_counter()

            retrieved_results = semantic_search(
                query=question,
                config=CONFIG,
                top_k=TOP_K
            )

            retrieval_latency = (
                time.perf_counter() - retrieval_start
            )

            if not retrieved_results:
                raise ValueError("No documents retrieved")

            context = build_context(retrieved_results)

            # ----------------------------------------
            # STEP 2: GENERATE ANSWER
            # ----------------------------------------

            generation_start = time.perf_counter()

            answer = generate_answer(
                query=question,
                retrieved_results=retrieved_results,
                conversation_history=[]
            )

            generation_latency = (
                time.perf_counter() - generation_start
            )

            # ----------------------------------------
            # STEP 3: EVALUATE CORRECTNESS
            # AND FAITHFULNESS
            # ----------------------------------------

            judge_result = evaluate_with_judge(
                question=question,
                answer=answer,
                context=context,
                expected_keywords=row["expected_keywords"]
            )

            # ----------------------------------------
            # STEP 4: EVALUATE CITATIONS
            # ----------------------------------------

            citation_accuracy = (
                calculate_citation_accuracy(
                    answer,
                    retrieved_results
                )
            )

            print("\n========== CITATION DEBUG ==========")

            print("\nGenerated Answer:")
            print(answer)

            print("\nExtracted Citations:")
            print(extract_citations(answer))

            print("\nRetrieved Document Pages:")

            for result in retrieved_results:

                metadata = result["metadata"]

                print(
                    metadata.get("source"),
                    "Page:",
                    metadata.get("page")
                )

            print("Citation Accuracy:", citation_accuracy)

            # ----------------------------------------
            # STEP 5: STORE RESULTS
            # ----------------------------------------

            record = {

                "question_id": question_id,

                "category": row["category"],

                "question": question,

                "answer": answer,

                "correctness_score": (
                    judge_result["correctness"]
                ),

                "faithfulness_score": (
                    judge_result["faithfulness"]
                ),

                "citation_accuracy": citation_accuracy,

                "retrieval_latency": retrieval_latency,

                "generation_latency": generation_latency,

                "total_latency": (
                    retrieval_latency + generation_latency
                ),

                "judge_reason": judge_result["judge_reason"],

                "status": "success"

            }

            results_list.append(record)

            print("\nGenerated Answer:")
            print(answer)

            print("\nEvaluation Scores:")
            print("Correctness:", judge_result["correctness"], "/ 5")
            print("Faithfulness:", judge_result["faithfulness"], "/ 5")
            print("Citation Accuracy:", round(citation_accuracy, 4))
            print("Generation Latency:", round(generation_latency, 2), "seconds")

        except Exception as error:

            print("Evaluation failed:", str(error))

            results_list.append({

                "question_id": question_id,
                "category": row["category"],
                "question": question,
                "answer": "",
                "correctness_score": None,
                "faithfulness_score": None,
                "citation_accuracy": None,
                "retrieval_latency": None,
                "generation_latency": None,
                "total_latency": None,
                "judge_reason": str(error),
                "status": "failed"

            })

    # =================================================
    # SAVE DETAILED RESULTS
    # =================================================

    results_df = pd.DataFrame(results_list)

    detailed_file = (
        OUTPUT_DIR / "answer_detailed_results.csv"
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
    ].copy()

    if successful_results.empty:
        print("\nNo successful evaluations.")
        return

    summary = {

        "configuration": CONFIG,

        "retrieval_method": "Semantic",

        "evaluated_questions": len(successful_results),

        "average_correctness": (
            successful_results["correctness_score"].mean()
        ),

        "average_faithfulness": (
            successful_results["faithfulness_score"].mean()
        ),

        "average_citation_accuracy": (
            successful_results["citation_accuracy"].mean()
        ),

        "average_generation_latency": (
            successful_results["generation_latency"].mean()
        ),

        "average_total_latency": (
            successful_results["total_latency"].mean()
        )

    }

    summary_df = pd.DataFrame([summary])

    summary_file = (
        OUTPUT_DIR / "answer_evaluation_summary.csv"
    )

    summary_df.to_csv(
        summary_file,
        index=False
    )

    # =================================================
    # DISPLAY SUMMARY
    # =================================================

    print("\n" + "=" * 65)
    print("ANSWER QUALITY EVALUATION SUMMARY")
    print("=" * 65)

    print(
        summary_df.to_string(index=False)
    )

    print("\nDetailed results:", detailed_file)
    print("Summary results:", summary_file)

    print(
        "\nFailed evaluations:",
        len(results_df) - len(successful_results)
    )

    print("\nAnswer evaluation completed!")


# =====================================================
# MAIN
# =====================================================

if __name__ == "__main__":

    evaluate_answers()
