# configure (db name, collection name, which embedding model, persistence configuration) and create vector db


from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings


def create_vector_store(embedding_function: Embeddings) -> Chroma:
    return Chroma(collection_name="atlas-rag", embedding_function=embedding_function)
