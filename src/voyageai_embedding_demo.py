from dotenv import load_dotenv

from embeddings.embeders import embed
from embeddings.loaders import get_docx_text
from embeddings.splitters import split_text
from files.searcher import search_files
from persistence.mongodb import get_client

# https://github.com/mongodb-developer/GenAI-Showcase/blob/6100a26c4923b25661f3df0cf05027a13939f705/notebooks/evals/voyageai-embeddings-eval.ipynb#L8

# Load environment variables from .env file
load_dotenv()

total_tokens = 0
cost_of_embedding = 0


def embed_document(doc_name: str, doc_path: str, category: str = None):
    global total_tokens, cost_of_embedding

    text = get_docx_text(doc_path)

    chunks = split_text(text, separators=["\n"], chunk_size=1000, chunk_overlap=200)

    collection_name = "procurement_documents"
    mongodb_client = get_client()
    # drop the collection if it exists
    # mongodb_client.drop_collection(collection_name=collection_name)

    # Create a collection if it doesn't exist
    if collection_name not in mongodb_client.list_collections():
        mongodb_client.create_collection(collection_name=collection_name)

    # Create a vector index on the collection if it doesn't exist
    # https://www.mongodb.com/docs/atlas/atlas-vector-search/vector-search-type/#create-a-mongodb-vector-search-index
    num_dimensions = 2048
    index_name = "procurement_documents_vector_index"
    mongodb_client.create_vector_index(
        index_name=index_name,
        collection_name=collection_name,
        field_to_index="embedding",
        num_dimensions=num_dimensions,
        similarity="cosine",
    )

    embeddings, tokens_used, cost_used = embed(chunks, num_dimensions=num_dimensions)
    print(f"Number of embeddings: {len(embeddings)}")
    total_tokens += tokens_used
    cost_of_embedding += cost_used
    # save the embeddings to the collection
    mongodb_client.insert_many(
        collection_name=collection_name,
        documents=[
            {
                "embedding": embedding,
                "doc_name": doc_name,
                "text": chunks[i],
                "category": category,
            }
            for i, embedding in enumerate[list[float]](embeddings)
        ],
    )


# All files
filepath = "/Users/ricardo.villanueva/Downloads/1. Sample documents"
files = search_files(filepath, extension_filter=[".docx"])

files_successfully_processed = []
files_failed_to_process = []

for file in files:
    print("\n\n")
    print("-" * 100)
    print(
        f"Embedding document {file['file_name']} in category {file['parent_folder']}..."
    )
    try:
        embed_document(
            file["file_name"], file["absolute_filepath"], category=file["parent_folder"]
        )
        files_successfully_processed.append(file)
    except Exception as e:
        print(f"Error embedding document {file['file_name']}: {e}")
        files_failed_to_process.append(file)

    print(f"Accumulated Total tokens: {total_tokens}")
    print(f"Accumulated Cost of embedding: {cost_of_embedding:.5f} USD")

print("-" * 100)
print("Summary:")
print(f"Total files processed: {len(files)}")
print(f"Files successfully processed: {len(files_successfully_processed)}")
print(f"Files failed to process: {len(files_failed_to_process)}")
print(f"Total tokens: {total_tokens}")
print(f"Total Cost of embedding: {cost_of_embedding:.5f} USD")

print("-" * 100)
print("Files successfully processed:")
for file in files_successfully_processed:
    print(f"File: {file['file_name']} in category {file['parent_folder']}")

print("-" * 100)
print("Files failed to process:")
for file in files_failed_to_process:
    print(f"File: {file['file_name']} in category {file['parent_folder']}")
