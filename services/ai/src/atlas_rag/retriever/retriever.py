from langchain_core.vectorstores import VectorStoreRetriever
from langchain_chroma import Chroma


def create_retriever(vector_store: Chroma, k: int = 4) -> VectorStoreRetriever:
    return vector_store.as_retriever(search_type="similarity", search_kwargs={"k": k})
