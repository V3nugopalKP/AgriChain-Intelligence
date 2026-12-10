
import streamlit as st
import requests

# ==========================================
# Configuration
# ==========================================

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="AgriChain Intelligence",
    page_icon="🌾",
    layout="wide"
)

# ==========================================
# Session State
# ==========================================

if "session_id" not in st.session_state:
    st.session_state.session_id = None

if "messages" not in st.session_state:
    st.session_state.messages = []


# ==========================================
# Sidebar
# ==========================================

st.sidebar.title("🌾 AgriChain Intelligence")

st.sidebar.write(
    "Agriculture and Food Supply Chain Knowledge Assistant"
)

if st.sidebar.button("New Conversation"):
    st.session_state.session_id = None
    st.session_state.messages = []
    st.rerun()

st.sidebar.divider()

st.sidebar.subheader("About")

st.sidebar.write(
    "Powered by Retrieval-Augmented Generation, "
    "FAISS, Sentence Transformers and Qwen 2.5 3B."
)


# ==========================================
# Main Interface
# ==========================================

st.title("🌾 AgriChain Intelligence")

st.caption(
    "Ask questions about agriculture, food safety, "
    "storage and supply chain management."
)

# Display previous messages

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message.get("sources"):
            with st.expander("View Sources"):
                for source in message["sources"]:
                    st.write(
                        f"- {source['document']} "
                        f"(Page {source['page']})"
                    )


# ==========================================
# User Input
# ==========================================

query = st.chat_input("Ask your question...")

if query:

    st.session_state.messages.append({
        "role": "user",
        "content": query
    })

    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):

        with st.spinner("Searching documents and generating answer..."):

            try:

                request_data = {
                    "question": query
                }

                if st.session_state.session_id:
                    request_data["session_id"] = st.session_state.session_id

                response = requests.post(
                    f"{API_URL}/chat",
                    json=request_data,
                    timeout=(10, 240)
                )

                if response.status_code != 200:
                    st.error(f"Status Code: {response.status_code}")
                    st.error(f"API Error: {response.text}")
                    st.stop()

                data = response.json()

                st.session_state.session_id = data["session_id"]

                answer = data["answer"]

                st.markdown(answer)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except requests.exceptions.RequestException as e:

                answer = f"API Error: {str(e)}"
                st.error(answer)

            st.rerun()
