from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader


def get_pdf_pages(pdf_file: str) -> list[str]:
    # https://python.langchain.com/docs/integrations/document_loaders/#common-file-types
    loader = PyPDFLoader(pdf_file)
    content = "\n\n".join([doc.page_content for doc in loader.load()])

    print(f"Text length: {len(content)} characters")
    return content


def get_docx_text(docx_file: str) -> list[str]:
    # https://python.langchain.com/docs/integrations/document_loaders/#common-file-types
    loader = Docx2txtLoader(docx_file)
    content = loader.load()[0].page_content

    print(f"Text length: {len(content)} characters")
    return content
