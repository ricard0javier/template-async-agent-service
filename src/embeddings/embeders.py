"""
VoyageAI Embedding Service

This module provides text embedding functionality using VoyageAI's embedding API.
It handles document embedding with cost tracking and token consumption monitoring.
"""

import voyageai
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Initialize VoyageAI client with API key from VOYAGE_API_KEY environment variable
vo = voyageai.Client()


def embed(
    inputs: list[str],
    model: str = "voyage-context-3",
    input_type: str = "document",
    num_dimensions: int = 1024,
) -> list[list[float]]:
    # https://docs.voyageai.com/docs/contextualized-chunk-embeddings#approach-2-contextualized-chunk-embeddings
    """
    Generate contextualized embeddings for input text using VoyageAI.

    This function processes a list of text inputs and returns their vector embeddings
    using VoyageAI's embedding model. It also tracks token consumption
    and calculates embedding costs.

    Args:
        inputs (list[str]): List of text strings to embed
        model (str, optional): VoyageAI model to use. Defaults to "voyage-context-3"
        input_type (str, optional): Type of input content. Defaults to "document", and could
        be "query" or "document".
        num_dimensions (int, optional): Number of dimensions of the embedding. Defaults to 1024.
    Returns:
        list[list[float]]: List of embedding vectors, where each vector is a list of floats

    Example:
        >>> texts = ["Hello world", "Python is great"]
        >>> embeddings = embed(texts)
        >>> print(len(embeddings))  # Number of embeddings
        >>> print(len(embeddings[0]))  # Dimension of each embedding

    Note:
        - Requires VOYAGE_API_KEY environment variable to be set
        - Prints token consumption and cost information to stdout
        - Cost calculation based on $0.00018 per 1K tokens (as of implementation)
    """
    # Generate contextualized embeddings
    embds_obj = vo.contextualized_embed(
        inputs=[inputs],
        model=model,
        input_type=input_type,
        output_dimension=num_dimensions,
    )

    # Track token usage and cost
    print(f"Total tokens consumed: {embds_obj.total_tokens}")
    cost_per_1k_tokens = 0.00018  # USD per 1K tokens
    cost_of_embedding = (embds_obj.total_tokens / 1000) * cost_per_1k_tokens
    print(f"Cost of embedding: {cost_of_embedding:.5f} USD")

    # Extract embeddings from response
    contextualized_chunk_embds = [
        emb for r in embds_obj.results for emb in r.embeddings
    ]

    print(
        f"Number of contextualized chunk embeddings: {len(contextualized_chunk_embds)}"
    )
    return (contextualized_chunk_embds, embds_obj.total_tokens, cost_of_embedding)
