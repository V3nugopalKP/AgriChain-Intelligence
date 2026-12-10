
import fitz
from pathlib import Path


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DOCUMENT_DIR = PROJECT_ROOT / "data" / "documents"


def load_pdf(file_path):
    """Extract text from each PDF page with metadata."""

    file_path = Path(file_path)
    documents = []

    try:
        with fitz.open(file_path) as pdf:

            for page_number, page in enumerate(pdf, start=1):

                text = page.get_text("text").strip()

                if not text:
                    continue

                documents.append({
                    "text": text,
                    "metadata": {
                        "source": file_path.name,
                        "file_path": str(file_path),
                        "page": page_number,
                        "format": "pdf",
                        "category": file_path.parent.name
                    }
                })

        print(
            f"Loaded: {file_path.name} | "
            f"Extracted pages: {len(documents)}"
        )

        return documents

    except Exception as e:
        print(f"Error processing {file_path.name}: {e}")
        return []


def load_all_pdfs():

    all_documents = []

    pdf_files = list(DOCUMENT_DIR.rglob("*.pdf"))

    print(f"\nTotal PDF files found: {len(pdf_files)}\n")

    for file_path in pdf_files:

        documents = load_pdf(file_path)

        all_documents.extend(documents)

    print("\n========== INGESTION SUMMARY ==========")
    print(f"Total PDFs: {len(pdf_files)}")
    print(f"Total extracted pages: {len(all_documents)}")

    return all_documents


if __name__ == "__main__":

    documents = load_all_pdfs()

    if documents:
        print("\nSample metadata:")
        print(documents[0]["metadata"])

        print("\nSample extracted text:")
        print(documents[0]["text"][:500])

    else:
        print("No PDF text extracted. Check your document folders.")
