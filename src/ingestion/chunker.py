
import json
from pathlib import Path

from transformers import AutoTokenizer


# ==========================================
# 1. CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "documents.json"

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "chunks"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Two configurations for experimentation
CHUNK_CONFIGS = {
    "config_A": {
        "chunk_size": 150,
        "overlap": 30
    },
    "config_B": {
        "chunk_size": 220,
        "overlap": 40
    }
}


# ==========================================
# 2. LOAD TOKENIZER
# ==========================================

print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    EMBEDDING_MODEL
)

tokenizer.model_max_length = 1000000
# ==========================================
# 3. CHUNK GENERATION
# ==========================================

def generate_chunks(documents, chunk_size, overlap):

    all_chunks = []

    step = chunk_size - overlap

    for document in documents:

        text = document["text"]

        metadata = document["metadata"]

        # Convert text into tokens
        tokens = tokenizer.encode(
            text,
            add_special_tokens=False
        )

        start = 0
        chunk_index = 0

        while start < len(tokens):

            end = min(start + chunk_size, len(tokens))

            chunk_tokens = tokens[start:end]

            chunk_text = tokenizer.decode(
                chunk_tokens,
                skip_special_tokens=True
            ).strip()

            if chunk_text:

                chunk = {
                    "chunk_id": (
                        f"{metadata['source']}_"
                        f"page{metadata['page']}_"
                        f"chunk{chunk_index}"
                    ),

                    "text": chunk_text,

                    "metadata": {
                        **metadata,
                        "chunk_index": chunk_index,
                        "chunk_size": chunk_size,
                        "overlap": overlap,
                        "token_count": len(chunk_tokens)
                    }
                }

                all_chunks.append(chunk)

            chunk_index += 1
            start += step

    return all_chunks


# ==========================================
# 4. SAVE CHUNKS
# ==========================================

def save_chunks(chunks, output_path):

    with open(output_path, "w", encoding="utf-8") as file:

        json.dump(
            chunks,
            file,
            ensure_ascii=False,
            indent=2
        )


# ==========================================
# 5. RUN EXPERIMENTS
# ==========================================

def run_chunking():

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_PATH}. "
            "Run document_processor.py first."
        )

    with open(INPUT_PATH, "r", encoding="utf-8") as file:
        documents = json.load(file)

    print("\n========== CHUNKING EXPERIMENTS ==========")

    print(f"Input pages: {len(documents)}")

    for config_name, config in CHUNK_CONFIGS.items():

        chunk_size = config["chunk_size"]
        overlap = config["overlap"]

        print(f"\nRunning {config_name}")

        chunks = generate_chunks(
            documents,
            chunk_size,
            overlap
        )

        output_path = (
            OUTPUT_DIR / f"{config_name}_chunks.json"
        )

        save_chunks(chunks, output_path)

        print(f"Chunk size: {chunk_size}")
        print(f"Overlap: {overlap}")
        print(f"Total chunks: {len(chunks)}")
        print(f"Saved: {output_path}")

    print("\nChunking experiments completed!")


if __name__ == "__main__":
    run_chunking()
