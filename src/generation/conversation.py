
from typing import List, Dict

from src.retrieval.reranker import retrieve_and_rerank
from src.generation.answer_generator import generate_answer


# ==========================================
# Conversation Manager
# ==========================================

class ConversationManager:

    def __init__(self, config="config_A", top_k=5):

        self.config = config
        self.top_k = top_k

        # Stores conversation messages
        self.history: List[Dict] = []

    # ======================================
    # Get Conversation History
    # ======================================

    def get_history(self):

        return self.history

    # ======================================
    # Clear Conversation
    # ======================================

    def clear_history(self):

        self.history = []

        print("Conversation history cleared.")

    # ======================================
    # Build Context from Conversation
    # ======================================

    def get_conversation_context(self, max_messages=6):

        recent_history = self.history[-max_messages:]

        context = ""

        for message in recent_history:

            role = message["role"]
            content = message["content"]

            context += f"{role.capitalize()}: {content}\n"

        return context

    # ======================================
    # Convert Follow-up into Standalone Query
    # ======================================

    def reformulate_query(self, query):

        if not self.history:
            return query

        conversation_context = self.get_conversation_context()

        prompt = f"""
You are a query reformulation assistant for an agriculture
and food supply chain knowledge system.

Your task is to rewrite the latest user question as a
standalone search query using the conversation history.

Instructions:
1. Resolve references such as "it", "they", "that", and "what about".
2. Preserve the original meaning of the user's question.
3. Do not answer the question.
4. Do not introduce new information.
5. If the question is already standalone, keep its meaning unchanged.
6. Return only the reformulated question.

CONVERSATION HISTORY:
{conversation_context}

LATEST USER QUESTION:
{query}

STANDALONE SEARCH QUERY:
"""

        import requests

        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "qwen2.5:3b",
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.1
                }
            },
            timeout=120
        )

        response.raise_for_status()

        reformulated_query = response.json().get("response", "").strip()

        return reformulated_query if reformulated_query else query

    # ======================================
    # Process User Message
    # ======================================

    def chat(self, query):

        print("\n" + "=" * 60)
        print("USER QUESTION")
        print("=" * 60)

        print(query)

        # Step 1: Reformulate the query
        standalone_query = self.reformulate_query(query)

        print("\nReformulated Query:")
        print(standalone_query)

        # Step 2: Retrieve relevant documents
        retrieved_results = retrieve_and_rerank(
            standalone_query,
            config=self.config,
            candidate_k=20,
            top_k=self.top_k
        )

        # Step 3: Generate answer
        answer = generate_answer(
            query=standalone_query,
            retrieved_results=retrieved_results,
            conversation_history=self.history
        )

        # Step 4: Store conversation
        self.history.append({
            "role": "user",
            "content": query
        })

        self.history.append({
            "role": "assistant",
            "content": answer
        })

        print("\n" + "=" * 60)
        print("ASSISTANT ANSWER")
        print("=" * 60)

        print(answer)

        return answer


# ==========================================
# Test Conversational RAG
# ==========================================


if __name__ == "__main__":

    conversation = ConversationManager()

    print("\nWelcome to AgriChain Intelligence!")
    print("Ask any question about agriculture and food supply chains.")
    print("Type 'exit' to quit or 'clear' to reset the conversation.")

    while True:

        query = input("\nYou: ").strip()

        if not query:
            continue

        if query.lower() == "exit":
            print("Goodbye!")
            break

        if query.lower() == "clear":
            conversation.clear_history()
            continue

        try:
            conversation.chat(query)

        except Exception as e:
            print(f"Error: {e}")

