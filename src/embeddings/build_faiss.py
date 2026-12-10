
import json
import numpy as np
import faiss

from pathlib import Path
from sentence_transformers import SentenceTransformer


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHUNK_DIR = PROJECT_ROOT / "data" / "processed" / "chunks"

VECTOR_DIR = PROJECT_ROOT / "vector_store"

VECTOR_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CONFIGS = ["config_A", "config_B"]


# ==========================================
# 2. LOAD EMBEDDING MODEL
# ==========================================

print("\nLoading embedding model...")

model = SentenceTransformer(MODEL_NAME)

print("Embedding model loaded successfully!")

print("Embedding dimension:", model.get_sentence_embedding_dimension())

print("Maximum sequence length:", model.max_seq_length)


# ==========================================
# 3. GENERATE EMBEDDINGS
# ==========================================

def generate_embeddings(chunks):

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return np.asarray(embeddings, dtype=np.float32)


# ==========================================
# 4. BUILD FAISS INDEX
# ==========================================

def build_faiss_index(config_name):

    print(f"\n========== {config_name} ==========")

    chunk_path = CHUNK_DIR / f"{config_name}_chunks.json"

    if not chunk_path.exists():
        print(f"Chunk file not found: {chunk_path}")
        return

    with open(chunk_path, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not chunks:
        print("No chunks available!")
        return

    print("Total chunks:", len(chunks))

    # Generate embeddings
    embeddings = generate_embeddings(chunks)

    print("Embedding shape:", embeddings.shape)

    # Create FAISS index using cosine similarity
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    # Save index
    index_path = VECTOR_DIR / f"{config_name}.faiss"

    faiss.write_index(index, str(index_path))

    # Save corresponding chunk metadata
    metadata_path = VECTOR_DIR / f"{config_name}_metadata.json"

    with open(metadata_path, "w", encoding="utf-8") as file:

        json.dump(
            chunks,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("FAISS index saved:", index_path)

    print("Metadata saved:", metadata_path)

    print("Indexed vectors:", index.ntotal)


# ==========================================
# 5. BUILD BOTH CONFIGURATIONS
# ==========================================

def main():

    for config_name in CONFIGS:

        build_faiss_index(config_name)

    print("\n========== FAISS BUILD COMPLETED ==========")


if __name__ == "__main__":
    main()
