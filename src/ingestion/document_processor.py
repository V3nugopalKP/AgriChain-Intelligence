
import json
import hashlib
import fitz
import pandas as pd

from pathlib import Path
from datetime import datetime

from src.ingestion.pdf_loader import load_pdf


# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DOCUMENT_DIR = PROJECT_ROOT / "data" / "documents"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

JSON_PATH = PROCESSED_DIR / "documents.json"
CSV_PATH = PROCESSED_DIR / "document_inventory.csv"
MANIFEST_PATH = PROCESSED_DIR / "manifest.json"


PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. FILE HASHING
# ==========================================

def calculate_hash(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(block)

    return sha256.hexdigest()


# ==========================================
# 3. LOAD EXISTING DATA
# ==========================================

def load_existing_data():

    if JSON_PATH.exists():
        with open(JSON_PATH, "r", encoding="utf-8") as file:
            documents = json.load(file)
    else:
        documents = []

    if MANIFEST_PATH.exists():
        with open(MANIFEST_PATH, "r", encoding="utf-8") as file:
            manifest = json.load(file)
    else:
        manifest = {}

    return documents, manifest


# ==========================================
# 4. DOCUMENT INVENTORY
# ==========================================

def create_inventory(pdf_files):

    inventory = []

    for file_path in pdf_files:

        try:
            with fitz.open(file_path) as pdf:
                total_pages = len(pdf)

            inventory.append({
                "document_name": file_path.name,
                "category": file_path.parent.name,
                "format": "PDF",
                "total_pages": total_pages,
                "file_size_mb": round(
                    file_path.stat().st_size / (1024 * 1024), 2
                ),
                "file_path": str(file_path),
                "sha256": calculate_hash(file_path)
            })

        except Exception as e:
            print(f"Inventory error: {file_path.name}: {e}")

    return inventory


# ==========================================
# 5. MAIN DOCUMENT PROCESSOR
# ==========================================

def process_documents():

    print("\n========== DOCUMENT PROCESSOR ==========\n")

    pdf_files = sorted(DOCUMENT_DIR.rglob("*.pdf"))

    print(f"PDF files discovered: {len(pdf_files)}")

    existing_documents, manifest = load_existing_data()

    current_paths = {
        str(path.resolve()) for path in pdf_files
    }

    # Remove documents that no longer exist
    existing_documents = [
        doc for doc in existing_documents
        if str(Path(doc["metadata"]["file_path"]).resolve())
        in current_paths
    ]

    # Remove deleted files from manifest
    manifest = {
        path: details
        for path, details in manifest.items()
        if path in current_paths
    }

    for file_path in pdf_files:

        file_path = file_path.resolve()
        path_key = str(file_path)

        try:
            file_hash = calculate_hash(file_path)

            previous_hash = manifest.get(
                path_key, {}
            ).get("sha256")

            # Skip unchanged documents
            if previous_hash == file_hash:

                print(f"SKIPPED (unchanged): {file_path.name}")
                continue

            print(f"\nPROCESSING: {file_path.name}")

            # Remove older extracted content for this file
            existing_documents = [
                doc for doc in existing_documents
                if str(Path(
                    doc["metadata"]["file_path"]
                ).resolve()) != path_key
            ]

            # Extract page-level content
            extracted_documents = load_pdf(file_path)

            existing_documents.extend(extracted_documents)

            manifest[path_key] = {
                "sha256": file_hash,
                "last_processed": datetime.now().isoformat(),
                "status": "processed"
            }

        except Exception as e:
            print(f"ERROR: {file_path.name}: {e}")

    # ======================================
    # 6. SAVE EXTRACTED DOCUMENTS
    # ======================================

    with open(JSON_PATH, "w", encoding="utf-8") as file:
        json.dump(
            existing_documents,
            file,
            ensure_ascii=False,
            indent=2
        )

    # ======================================
    # 7. SAVE MANIFEST
    # ======================================

    with open(MANIFEST_PATH, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)

    # ======================================
    # 8. GENERATE INVENTORY CSV
    # ======================================

    inventory = create_inventory(pdf_files)

    inventory_df = pd.DataFrame(inventory)

    inventory_df.to_csv(CSV_PATH, index=False)

    # ======================================
    # 9. FINAL SUMMARY
    # ======================================

    print("\n========== PROCESSING SUMMARY ==========")

    print(f"Total PDF documents: {len(pdf_files)}")
    print(f"Total extracted pages: {len(existing_documents)}")

    print(f"JSON saved: {JSON_PATH}")
    print(f"Inventory saved: {CSV_PATH}")
    print(f"Manifest saved: {MANIFEST_PATH}")

    print("\nDocument processing completed!")


if __name__ == "__main__":
    process_documents()
