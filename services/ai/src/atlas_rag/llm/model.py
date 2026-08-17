from langchain_openai import ChatOpenAI


def create_chat_model() -> ChatOpenAI:
    return ChatOpenAI(model="gpt-4.1-mini", temperature=0)
