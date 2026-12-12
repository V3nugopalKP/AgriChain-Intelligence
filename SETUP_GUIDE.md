# AgriChain Intelligence – Setup Guide

## 1. Prerequisites

Install the following before running the project:

- Python 3.10.11
- Git
- Ollama
- Qwen 2.5 3B model

## 2. Clone the Repository

```bash
git clone <https://github.com/V3nugopalKP/AgriChain-Intelligence>
cd AgriChain-Intelligence
```

## 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

If using Command Prompt:

```cmd
venv\Scripts\activate
```

## 4. Install Dependencies

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install project dependencies:

```bash
pip install -r requirements.txt
```

## 5. Configure Ollama

Install Ollama from:

https://ollama.com/download

Download the required model:

```bash
ollama pull qwen2.5:3b
```

Verify that the model is available:

```bash
ollama list
```

Ensure Ollama is running before starting the application.

The application uses the local Ollama endpoint:

```text
http://localhost:11434/api/generate
```

## 6. Pre-generated Vector Indexes

The repository includes pre-generated FAISS indexes and metadata:

```text
vector_store/
├── config_A.faiss
├── config_A_metadata.json
├── config_B.faiss
└── config_B_metadata.json
```

The processed chunk files are also required for keyword-based BM25 retrieval:

```text
data/processed/chunks/
├── config_A_chunks.json
└── config_B_chunks.json
```

These files allow the application to use the existing indexes without running document ingestion, chunking, or embedding generation again.

## 7. Start the Backend

From the project root, run:

```bash
uvicorn src.api.main:app --reload
```

The FastAPI backend will be available at:

```text
http://127.0.0.1:8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

## 8. Start the Frontend

Open a second terminal, activate the virtual environment, and run:

```bash
streamlit run app.py
```

The Streamlit application will open in the browser.

## 9. Important Notes

- Keep Ollama running while using the application.
- The Qwen 2.5 3B model runs locally through Ollama.
- The application uses pre-generated FAISS indexes.
- Processed chunk JSON files are required for BM25 keyword retrieval.
- The first execution may download embedding and reranking models from Hugging Face if they are not already cached.
- Running the ingestion and index-generation scripts is not required for normal application usage.