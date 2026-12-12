# AgriChain Intelligence

### A Domain-Specific Retrieval-Augmented Generation Framework for Food Supply Chain Knowledge Management

AgriChain Intelligence is a domain-specific Retrieval-Augmented Generation (RAG) application designed to help users retrieve and understand information from food supply chain documents.

The system processes publicly available PDF documents covering food safety, international standards, post-harvest practices, storage, and transportation. It combines semantic search, keyword-based retrieval, hybrid search, and reranking to retrieve relevant information and generate context-aware answers with source citations.

## Key Features

- **PDF Document Processing:** Extracts text and page-level metadata from PDF documents.
- **Configurable Text Chunking:** Supports two chunking configurations to evaluate retrieval performance.
- **Semantic Search:** Uses sentence embeddings and FAISS for similarity-based retrieval.
- **Keyword Search:** Uses BM25 for keyword-based document retrieval.
- **Hybrid Retrieval:** Combines semantic and keyword search using Reciprocal Rank Fusion (RRF).
- **Cross-Encoder Reranking:** Reorders retrieved passages based on query relevance.
- **Context-Aware Answer Generation:** Uses Qwen 2.5 3B through Ollama to generate answers from retrieved context.
- **Source Citations:** Provides document filenames and page references to support generated answers.
- **Conversational Interface:** Supports follow-up questions using conversation history.
- **REST API:** Provides endpoints through FastAPI.
- **Interactive Frontend:** Provides a Streamlit-based user interface.

## System Architecture

The application follows a modular RAG architecture consisting of document ingestion, preprocessing, retrieval, reranking, answer generation, and user interaction.

```text
          PDF Documents
                |
                v
       Document Processing
                |
                v
          Text Chunking
                |
                v
       Embedding Generation
                |
                v
          FAISS Index
                |
       +--------+--------+
       |                 |
       v                 v
  Semantic Search   BM25 Search
       |                 |
       +--------+--------+
                |
                v
       Hybrid Retrieval
                |
                v
        RRF Combination
                |
                v
       Cross-Encoder
          Reranking
                |
                v
       Context Construction
                |
                v
        Qwen 2.5 3B
           (Ollama)
                |
                v
       Answer with Citations
                |
                v
        Streamlit Interface
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python 3.10.11 |
| PDF Processing | PyMuPDF |
| Text Embeddings | Sentence Transformers |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database | FAISS |
| Keyword Retrieval | BM25 (rank-bm25) |
| Hybrid Retrieval | Reciprocal Rank Fusion (RRF) |
| Reranking | Cross-Encoder |
| Reranking Model | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| Large Language Model | Qwen 2.5 3B |
| LLM Runtime | Ollama |
| Backend | FastAPI |
| Frontend | Streamlit |

## Dataset and Knowledge Base

The knowledge base contains 12 publicly available PDF documents covering different areas of the food supply chain.

- Total documents: 12
- Total pages: Approximately 1,041
- Format: PDF

### Document Categories

- International Standards
- Food Safety
- Agriculture and Post-Harvest Practices
- Storage and Transportation

The documents are organized under:

```text
data/documents/
├── international_standards/
├── food_safety/
├── agriculture_postharvest/
└── storage_transportations/
```

## Retrieval Configurations

Two chunking configurations are implemented to study the effect of chunk size and overlap on retrieval performance.

| Parameter | Config A | Config B |
|---|---:|---:|
| Chunk Size | 150 tokens | 220 tokens |
| Chunk Overlap | 30 tokens | 40 tokens |
| Generated Chunks | 3,480 | 2,480 |

Both configurations have pre-generated FAISS indexes and metadata files included in the repository.

## Experimental Evaluation

A benchmark containing 30 questions was developed to evaluate the system.

The benchmark includes:

- Direct factual questions
- Multi-document questions
- Conversational follow-up questions
- Ambiguous questions
- Out-of-scope questions

Retrieval evaluation was conducted using 15 direct factual and multi-document questions.

Four retrieval methods were evaluated under both chunking configurations, resulting in eight experiments and 120 individual retrieval evaluation runs.

### Retrieval Results

| Configuration | Retrieval Method | Precision@5 | Recall@5 |
|---|---|---:|---:|
| A | BM25 | 0.1733 | 0.5556 |
| A | Semantic | 0.2533 | 0.7000 |
| A | Hybrid | 0.2267 | 0.6778 |
| A | Hybrid + Reranking | 0.2533 | 0.7444 |
| B | BM25 | 0.2133 | 0.6444 |
| B | Semantic | 0.2800 | 0.7667 |
| B | Hybrid | 0.2267 | 0.6889 |
| B | Hybrid + Reranking | 0.2400 | 0.7111 |

### Answer Generation Evaluation

| Metric | Result |
|---|---:|
| Correctness | 4/5 |
| Faithfulness | 5/5 |
| Citation Filename-Page Matching Accuracy | 1.0 |
| Generation Latency | 51.65 seconds |

*Citation matching accuracy measures whether the generated filename and page reference match a retrieved source. It does not represent claim-level citation entailment.*

## Project Structure

## Project Structure

```text
AgriChain-Intelligence/
│
├── data/
│   ├── documents/
│   │   ├── international_standards/
│   │   ├── food_safety/
│   │   ├── agriculture_postharvest/
│   │   └── storage_transportations/
│   │
│   └── processed/
│       └── chunks/
│           ├── config_A_chunks.json
│           └── config_B_chunks.json
│
├── vector_store/
│   ├── config_A.faiss
│   ├── config_A_metadata.json
│   ├── config_B.faiss
│   └── config_B_metadata.json
│
├── src/
│   ├── ingestion/
│   ├── retrieval/
│   ├── generation/
│   └── api/
│
├── evaluation/
│   └── results/
│
├── docs/
│   ├── architecture/
│   │   └── system_architecture.png
│   │
│   ├── assignment/
│   │
│   ├── report/
│   │   └── AgriChain_Intelligence_Final_Report.pdf
│   │
│   └── screenshots/
│
├── app.py
├── requirements.txt
├── README.md
├── SETUP_GUIDE.md
└── ADDING_NEW_PDF.md
```

**Documentation folders:**

- `architecture/` – System architecture diagram.
- `assignment/` – Internship assignment materials.
- `report/` – Final technical project report.
- `screenshots/` – Application and evaluation screenshots.

## Installation and Setup

### Prerequisites

- Python 3.10.11
- Git
- Ollama

### 1. Clone the Repository

```bash
git clone https://github.com/V3nugopalKP/AgriChain-Intelligence
cd AgriChain-Intelligence
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Download the LLM

Install Ollama and pull the required model:

```bash
ollama pull qwen2.5:3b
```

Verify the model:

```bash
ollama list
```

### 5. Start the Backend

```bash
uvicorn src.api.main:app --reload
```

API documentation:

http://127.0.0.1:8000/docs

### 6. Start the Frontend

Open another terminal, activate the virtual environment, and execute:

```bash
streamlit run app.py
```

The Streamlit interface will be available in your browser.

For detailed instructions, refer to [SETUP_GUIDE.md](SETUP_GUIDE.md).

## Adding New Documents

The project supports updating its knowledge base by processing additional PDF documents.

The update workflow involves:

1. Adding the PDF to the appropriate document category.
2. Running document processing.
3. Regenerating text chunks.
4. Generating embeddings.
5. Rebuilding the FAISS indexes.
6. Restarting and testing the application.

Refer to [ADDING_NEW_PDF.md](ADDING_NEW_PDF.md) for the detailed procedure.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API welcome and status |
| GET | `/health` | Health check |
| POST | `/ask` | Submit a question and retrieve an answer |
| POST | `/chat` | Conversational question answering |
| DELETE | `/chat/{session_id}` | Clear a conversation session |

Interactive API documentation is available at `/docs`.

## Limitations

- Answer generation can be slower on CPU-only systems.
- The conversational session history is maintained in application memory.
- Retrieval quality depends on document quality, chunking, and retrieval configuration.
- Citation matching does not independently verify every generated claim against its cited passage.
- Newly added documents require the ingestion and index-generation workflow before they become searchable.

## Future Enhancements

- Incremental document ingestion and index updates.
- GPU-accelerated inference and embedding generation.
- Improved hybrid retrieval and reranking strategies.
- More comprehensive conversational evaluation.
- Enhanced source previews and document navigation.
- Scalable document and vector index management.

## Documentation

- [Setup Guide](SETUP_GUIDE.md)
- [Adding New PDF Documents](ADDING_NEW_PDF.md)

- ## Final Year Project Report

The complete technical report for AgriChain Intelligence is available here:

[View Final Year Project Report (PDF)](docs/report/Final_Report.pdf.pdf)

## Acknowledgement

Developed as part of the **Farm to Plate – Vidya Internship** assignment.

