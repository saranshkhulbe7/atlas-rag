from pathlib import Path

from src.atlas_rag.chunking.chunker import chunk_documents
from src.atlas_rag.ingestion.loader import load_document


def format_heading(heading):
    dash_format = "-" * 3
    return f"\n{dash_format}{heading}{dash_format}"


def format_field(key, value):
    return f"{key}: {value}"


def main():
    document_path = Path("data/documents/doc.pdf")
    pages = load_document(document_path)
    chunks = chunk_documents(documents=pages, chunk_size=1000, chunk_overlap=200)

    print(format_heading("Ingestion"))
    print(format_field("Total Pages", len(pages)))

    print(format_heading("Chunking"))
    print(format_field("Total Chunk", len(chunks)))

    print(format_heading("First Chunk"))
    print(format_field("Metadata", chunks[0].metadata))
    print(chunks[0].page_content[:100])


if __name__ == "__main__":
    main()
