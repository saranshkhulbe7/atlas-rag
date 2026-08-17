from pathlib import Path
from dotenv import load_dotenv
from src.atlas_rag.embeddings.model import create_embedding_model
from src.atlas_rag.chunking.chunker import chunk_documents
from src.atlas_rag.ingestion.loader import load_document


def format_heading(heading):
    dash_format = "-" * 3
    return f"\n{dash_format} {heading} {dash_format}"


def format_field(key, value):
    return f"{key}: {value}"


def main():
    load_dotenv()
    document_path = Path("data/documents/doc.pdf")
    pages = load_document(document_path)
    chunks = chunk_documents(documents=pages, chunk_size=1000, chunk_overlap=200)
    embedding_model = create_embedding_model()
    vectors = embedding_model.embed_documents([chunk.page_content for chunk in chunks])

    print(format_heading("Ingestion"))
    print(format_field("Total Pages", len(pages)))

    print(format_heading("Chunking"))
    print(format_field("Total Chunk", len(chunks)))

    print(format_heading("Embeddings"))
    print(format_field("Total vectors", len(vectors)))
    print(format_field("Dimensions", len(vectors[0])))
    print(format_field("First 10 values", vectors[0][:10]))


if __name__ == "__main__":
    main()
