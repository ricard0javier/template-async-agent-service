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
11.4.4 Each Party shall comply with all applicable Trade Controls related to its activities under this 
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
                "limit": 5,
                "numCandidates": 100,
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
                "parent_folder": 1,
            }
        },
    ],
)
print(f"Number of relevant documents: {len(relevant_documents)}")

reranked_documents = rerank(query, [doc["text"] for doc in relevant_documents], top_k=3)


print(f"Number of reranked documents: {len(reranked_documents)}")
for r in reranked_documents:
    print(f"Document: {r.document}")
    print(f"Relevance Score: {r.relevance_score}")
    print()


# Query LLM with reranked documents
# https://docs.claude.com/en/docs/build-with-claude/prompt-engineering/be-clear-and-direct
relevant_clauses = "\nClause: ".join([doc.document for doc in reranked_documents])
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
    - "is_similar": "True if the input is contained in the clause, False otherwise"
    - "similarity_level": "High if the input is contained in the clause, Medium if the input is partially contained in the clause, Low if the input is not contained in the clause, or None if the input is not a clause"
"""

llm_context = """
[{
    "clause": "The clause that is most similar to the input",
    "is_similar": true,
    "similarity_level": "High"
},
{
    "clause": "The clause that is most similar to the input",
    "is_similar": false,
    "similarity_level": "None"
},
{
    "clause": "The clause that is most similar to the input",
    "is_similar": true,
    "similarity_level": "Medium"
}
]
"""


llm_response = infer(llm_query, llm_context, model="claude-sonnet-4-5")
print(f"LLM Response: {llm_response[0].text}")
