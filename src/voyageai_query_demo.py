from dotenv import load_dotenv

from embeddings.embeders import embed
from embeddings.rerankers import rerank
from llms.inferers import infer
from persistence.mongodb import get_client

# Load environment variables from .env file
load_dotenv()

# Create a collection if it doesn't exist
collection_name = "procurement_documents"
mongodb_client = get_client()

# Create a vector index on the collection if it doesn't exist
num_dimensions = 2048
index_name = "procurement_documents_vector_index"
field_to_index = "embedding"

# embed query
instruction = "Act as a legal expert, and find the clauses that are most similar to the following clause: \n\n"
clause2 = """
Cats are not allowed in the office.
"""
clause = """
Each Party shall comply with all applicable Trade Controls related to its activities under this 
Supplier Agreement or any Purchase Agreement. Neither Party shall be required to undertake any activity 
that would breach, or result in sanctions or penalties under, such Trade Controls. Each Party shall promptly notify the other if it becomes aware of any obligation to engage in such prohibited activities.
"""
query = instruction + clause
queryVector = embed([query], num_dimensions=num_dimensions, input_type="query")

# Query the collection
# https://www.mongodb.com/docs/atlas/atlas-vector-search/vector-search-stage/?deployment-type=atlas&interface-atlas-only=driver&language-atlas-only=python
relevant_documents = mongodb_client.aggregate(
    collection_name=collection_name,
    pipeline=[
        {
            "$vectorSearch": {
                "index": index_name,
                "limit": 10,
                "numCandidates": 200,
                "path": field_to_index,
                "queryVector": queryVector[0][0],
            }
        },
        {
            "$project": {
                "doc_name": 1,
                "text": 1,
                "score": {"$meta": "vectorSearchScore"},
                "category": 1,
            }
        },
    ],
)
print(f"Number of relevant documents: {len(relevant_documents)}")

(reranked_documents, reranking_tokens_used, reranking_cost_of_reranking) = rerank(
    query, [doc["text"] for doc in relevant_documents], top_k=3
)

# Create a new list of documents with the reranked documents and with the original properties in the relevant_documents list
reranked_full_documents = [
    {**relevant_documents[r.index], **{"relevance_score": r.relevance_score}}
    for r in reranked_documents
]

print(f"Number of reranked documents: {len(reranked_full_documents)}")
for r in reranked_full_documents:
    print(f"ID: {r['_id']}")
    print(f"Doc Name: {r['doc_name']}")
    print(f"Document: {r['text']}")
    print(f"Category: {r['category']}")
    print(f"Score: {r['score']}")
    print(f"Relevance Score: {r['relevance_score']}")
    print()


# Query LLM with reranked documents
# https://docs.claude.com/en/docs/build-with-claude/prompt-engineering/be-clear-and-direct
relevant_clauses = "\n".join(
    f"Category: {relevant_documents[doc.index]['category']}, Clause:{doc.document}"
    for doc in reranked_documents
)
llm_query = f"""
Act as an expert agent that responds in JSON format and is a legal expert.
Given the input clause <clause>, identify which of the context clauses <context_clauses> is most similar to the input clause.

Input clause: 
<clause>
    {clause}
</clause>

Context clauses:
<context_clauses>
    {relevant_clauses}
</context_clauses>

Rules:
- Only return the a JSON array of objects, no other text.
- The JSON array of objects should be valid JSON.
- Do not prefix the response with non-json text, like "Wait, let me provide the actual analysis:"
- Do not wrap the JSON array of objects in ```json...``` wrappers.
- Every JSON object in the array should have the following fields:
    - "clause": "The clause that is most similar to the input"
    - "category": "The category of the clause"
    - "is_similar": "True if the input is contained in the clause, False otherwise"
    - "similarity_level": "High if the input is contained in the clause, Medium if the input is partially contained in the clause, Low if the input is not contained in the clause, or None if the input is not a clause"
"""

llm_context = """
[{
    "clause": "The clause that is most similar to the input",
    "category": "The category of the clause",
    "is_similar": true,
    "similarity_level": "High"
},
{
    "clause": "The clause that is most similar to the input",
    "category": "The category of the clause",
    "is_similar": false,
    "similarity_level": "None"
},
{
    "clause": "The clause that is most similar to the input",
    "category": "The category of the clause",
    "is_similar": true,
    "similarity_level": "Medium"
}
]
"""

(llm_response, input_tokens, output_tokens) = infer(
    llm_query, llm_context, model="claude-sonnet-4-5"
)
cost_of_llm = (input_tokens * (3 / 1000000)) + (output_tokens * (15 / 1000000))
print("-" * 100)
if len(llm_response) > 0:
    print(f"LLM Response: {llm_response[0].text}")
else:
    print("No LLM response")

print(f"Total reranking tokens: {reranking_tokens_used}")
print(f"Cost of reranking: {reranking_cost_of_reranking:.5f} USD")

print(f"Total LLM tokens: {input_tokens + output_tokens}")
print(f"Cost of LLM: {cost_of_llm:.5f} USD")

print("-" * 100)
print(f"Total Cost: {reranking_cost_of_reranking + cost_of_llm:.5f} USD")
