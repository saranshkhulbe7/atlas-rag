from pathlib import Path
from dotenv import load_dotenv
from src.atlas_rag.generation.generator import generate_answer
from src.atlas_rag.llm.model import create_chat_model
from src.atlas_rag.retriever.retriever import create_retriever
from src.atlas_rag.vectorstore.store import create_vector_store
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
    vector_store = create_vector_store(embedding_function=embedding_model)
    vector_store.add_documents(chunks)
    retriever = create_retriever(vector_store=vector_store, k=4)
    query = input(format_heading("Ask Atlas RAG: "))
    retrieved_documents = retriever.invoke(query)
    chat_model = create_chat_model()
    answer = generate_answer(
        query=query, documents=retrieved_documents, chat_model=chat_model
    )

    print(format_heading("Answer"))
    print(answer)

    print(format_heading("Sources"))
    for document in retrieved_documents:
        print(
            format_field(
                "Source",
                f"{document.metadata['source']} (page: {document.metadata['page_number']})",
            )
        )


if __name__ == "__main__":
    main()
