from pathlib import Path
from pypdf import PdfReader
from langchain_core.documents import Document


# return a list of pages, each page is a document


def load_document(file_path: Path) -> list[Document]:
    reader = PdfReader(file_path)

    documents: list[Document] = []
    for page_index, page in enumerate(reader.pages):
        text = page.extract_text() or ""

        documents.append(
            Document(
                page_content=text.strip(),
                metadata={"source": str(file_path), "page_number": page_index + 1},
            )
        )

    return documents
