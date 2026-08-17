from langchain_core.documents import Document
from langchain_core.prompts import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
)
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser


def generate_answer(query: str, documents: list[Document], chat_model: ChatOpenAI):
    context = "\n\n".join(document.page_content for document in documents)

    prompt = ChatPromptTemplate.from_messages(
        [
            SystemMessagePromptTemplate.from_template(
                """
                You are AtlasRAG, a question-answering assistant.
                Answer the user's question using only the provided context.
                If the answer cannot be found in the context, say:
                "I don't have enough information in the provided documents."
                                                      
                Do not make up information.
                                                      
                Context:
                {context}
                """
            ),
            HumanMessagePromptTemplate.from_template(
                """
                {query}
                """
            ),
        ]
    )

    chain = prompt | chat_model | StrOutputParser()

    return chain.invoke({"query": query, "context": context})
