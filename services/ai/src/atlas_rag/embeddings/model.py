from langchain_openai import OpenAIEmbeddings


def create_embedding_model() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(model="text-embedding-3-small")
