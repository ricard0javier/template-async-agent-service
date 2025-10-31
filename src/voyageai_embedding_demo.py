from dotenv import load_dotenv

from embeddings.embeders import embed
from embeddings.loaders import get_docx_text
from embeddings.splitters import split_text
from persistence.mongodb import get_client

# https://github.com/mongodb-developer/GenAI-Showcase/blob/6100a26c4923b25661f3df0cf05027a13939f705/notebooks/evals/voyageai-embeddings-eval.ipynb#L8

# Load environment variables from .env file
load_dotenv()

doc_name = "Guidance Manual - Mandatory Clauses"
doc_path = f"/Users/ricardo.villanueva/Downloads/{doc_name}.docx"

text = get_docx_text(doc_path)

chunks = split_text(text, separators=["\n"], chunk_size=1000, chunk_overlap=200)

collection_name = "procurement_documents"
mongodb_client = get_client()
# drop the collection if it exists
mongodb_client.drop_collection(collection_name=collection_name)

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

embeddings = embed(chunks, num_dimensions=num_dimensions)
print(f"Number of embeddings: {len(embeddings)}")

# save the embeddings to the collection
mongodb_client.insert_many(
    collection_name=collection_name,
    documents=[
        {"embedding": embedding, "doc_name": doc_name, "text": chunks[i]}
        for i, embedding in enumerate[list[float]](embeddings)
    ],
)
