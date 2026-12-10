
import requests
from typing import List, Dict

# ==========================================
# Ollama Configuration
# ==========================================

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:3b"


# ==========================================
# Build Context from Retrieved Documents
# ==========================================

def build_context(results: List[Dict]) -> str:

    context = ""

    for i, result in enumerate(results, start=1):

        metadata = result.get("metadata", {})

        source = metadata.get("source", "Unknown source")
        page = metadata.get("page", "Unknown page")
        text = result.get("text", "")

        context += (
            f"\n[Document {i}]\n"
            f"Source: {source}\n"
            f"Page: {page}\n"
            f"Content: {text}\n"
        )

    return context


# ==========================================
# Generate Answer using Ollama
# ==========================================


def generate_answer(
    query: str,
    retrieved_results: List[Dict],
    conversation_history: List[Dict] = None
) -> str:

    if not retrieved_results:
        return "I could not find sufficient information in the available documents."

    context = build_context(retrieved_results)

    # Keep only the last 4 conversation messages
    history_text = ""

    if conversation_history:
        for message in conversation_history[-4:]:
            role = message.get("role", "user")
            content = message.get("content", "")

            history_text += f"{role.capitalize()}: {content}\n"

    
    prompt = f"""
    You are AgriChain Intelligence, an agriculture and food
    supply chain knowledge assistant.

    Your task is to answer the user's question using ONLY
    the retrieved document context.

    STRICT RULES:

    1. Answer using information explicitly available in the documents.
    2. Do not invent facts, figures, recommendations or references.
    3. Every factual paragraph must include a citation.
    4. Use the exact source filename and page number provided
    in the document context.
    5. Use this exact citation format:

    (Source: filename.pdf, Page: 35)

    6. Never use generic citations such as [Document 1].
    7. Never invent filenames or page numbers.
    8. If the documents do not contain sufficient evidence,
    clearly state that the information is unavailable.
    9. Keep the answer clear and concise.

    CONVERSATION:
    {history_text if history_text else "No previous conversation."}

    RETRIEVED DOCUMENTS:
    {context}

    USER QUESTION:
    {query}

    ANSWER:
"""


    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "keep_alive": "30m",
        "options": {
            "temperature": 0.2,
            "num_predict": 250,
            "num_ctx": 2048,
            "top_k": 30,
            "top_p": 0.9
        }
    }

    try:

        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=(10, 180)
        )

        response.raise_for_status()

        result = response.json()

        answer = result.get("response", "").strip()

        # ======================================
        # PERFORMANCE INFORMATION
        # ======================================

        prompt_tokens = result.get("prompt_eval_count", 0)
        generated_tokens = result.get("eval_count", 0)

        prompt_time = (
            result.get("prompt_eval_duration", 0) / 1e9
        )

        generation_time = (
            result.get("eval_duration", 0) / 1e9
        )

        total_time = (
            result.get("total_duration", 0) / 1e9
        )

        tokens_per_second = (
            generated_tokens / generation_time
            if generation_time > 0 else 0
        )

        print("\n========== OLLAMA PERFORMANCE ==========")

        print("Prompt tokens:", prompt_tokens)
        print("Generated tokens:", generated_tokens)

        print("Prompt processing:", round(prompt_time, 2), "seconds")

        print("Generation:", round(generation_time, 2), "seconds")

        print("Total Ollama time:", round(total_time, 2), "seconds")

        print("Tokens/second:", round(tokens_per_second, 2))

        return answer if answer else "The model returned an empty response."

    except requests.exceptions.ConnectionError:
        return "Could not connect to Ollama. Please ensure Ollama is running."

    except requests.exceptions.Timeout:
        return "The request timed out. Please try again."

    except requests.exceptions.RequestException as e:
        return f"Error generating answer: {str(e)}"



# ==========================================
# Test the Answer Generator
# ==========================================

if __name__ == "__main__":

    from src.retrieval.reranker import retrieve_and_rerank

    query = "What precautions should be taken when storing fresh vegetables?"

    retrieved_results = retrieve_and_rerank(
        query,
        config="config_A",
        candidate_k=20,
        top_k=3
    )

    answer = generate_answer(
        query=query,
        retrieved_results=retrieved_results
    )

    print("\n" + "=" * 60)
    print("USER QUESTION")
    print("=" * 60)
    print(query)

    print("\n" + "=" * 60)
    print("GENERATED ANSWER")
    print("=" * 60)
    print(answer)
