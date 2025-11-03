from langchain_text_splitters import RecursiveCharacterTextSplitter

# TODO: Split based on semantics
# https://python.langchain.com/docs/how_to/semantic-chunker/


def split_text(
    documents: list[str],
    separators: list[str] = ["\n"],
    chunk_size: int = 100,
    chunk_overlap: int = 0,
) -> list[str]:
    # https://docs.langchain.com/oss/python/integrations/splitters/index#text-splitters
    text_splitter = RecursiveCharacterTextSplitter(
        separators=separators, chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )

    chunks = text_splitter.split_text(documents)
    print(f"Number of chunks: {len(chunks)}")
    print(
        f"Average length per chunk: {int(sum(len(chunk) for chunk in chunks) / len(chunks))} characters"
    )
    return chunks
