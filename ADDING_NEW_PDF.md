# Adding New PDF Documents to AgriChain Intelligence

This guide explains how to add new PDF documents to the AgriChain Intelligence knowledge base and make their contents available for retrieval and question answering.

## 1. Add the New PDF

Place the new PDF inside the appropriate document category folder.

Example:

```text
data/
└── documents/
    ├── international_standards/
    ├── food_safety/
    ├── agriculture_postharvest/
    │   ├── existing_document.pdf
    │   └── new_document.pdf
    └── storage_transportations/
```

## 2. Run Document Processing

Open the terminal in the project root directory and execute:

```bash
python -m src.ingestion.document_processor
```

This extracts text and page information from the available PDF documents.

Check the terminal output to verify that the new document has been processed successfully.

## 3. Regenerate Text Chunks

After document processing, execute the chunk-generation script:

```bash
python -m src.ingestion.chunker
```

This generates the updated chunk files for both configurations:

```text
data/processed/chunks/
├── config_A_chunks.json
└── config_B_chunks.json
```

The project uses the following chunking configurations:

| Configuration | Chunk Size | Overlap |
|---|---:|---:|
| Config A | 150 tokens | 30 tokens |
| Config B | 220 tokens | 40 tokens |

## 4. Rebuild FAISS Indexes

After generating the updated chunks, rebuild the vector indexes:

```bash
python -m src.retrieval.build_faiss
```

This generates the updated FAISS indexes and metadata:

```text
vector_store/
├── config_A.faiss
├── config_A_metadata.json
├── config_B.faiss
└── config_B_metadata.json
```

The embedding model used is:

`sentence-transformers/all-MiniLM-L6-v2`

## 5. Restart the Application

Start the FastAPI backend:

```bash
uvicorn src.api.main:app --reload
```

Start the Streamlit frontend in another terminal:

```bash
streamlit run app.py
```

Ensure Ollama is running and the required model is available:

```bash
ollama list
```

The application uses Qwen 2.5 3B through the local Ollama endpoint.

## 6. Verify the New Document

Ask a question related to information contained in the newly added PDF.

Verify the following:

- The application retrieves information from the new document.
- The generated answer is relevant to the question.
- The source filename is displayed correctly.
- The cited page number corresponds to the source document.

## 7. Important Notes

- Adding a PDF alone does not automatically update the knowledge base.
- Document processing, chunk generation, and embedding generation must be performed again.
- Both Config A and Config B indexes should be rebuilt if both configurations are to include the new document.
- BM25 keyword retrieval uses the updated chunk JSON files and rebuilds its index in memory during retrieval.
- The existing indexes may be overwritten during regeneration. Keep backups until the updated indexes are verified.
- Rebuilding the indexes from the document collection can take time depending on the number and size of PDFs.
- Normal application usage does not require rebuilding indexes unless documents are added or modified.

## Workflow Summary

```text
Add PDF
   ↓
Document Processing
   ↓
Chunk Generation
   ↓
Embedding Generation
   ↓
FAISS Index Update
   ↓
Restart Application
   ↓
Verify Retrieval
```

