import voyageai

# This will automatically use the environment variable VOYAGE_API_KEY.
vo = voyageai.Client()


def rerank(query: str, documents: list[str], top_k: int = 3) -> list[str]:
    # https://blog.voyageai.com/2025/08/11/rerank-2-5/
    # https://docs.voyageai.com/docs/reranker
    reranking = vo.rerank(query, documents, model="rerank-2.5", top_k=top_k)
    print(
        f"{len(documents)} documents provided, {len(reranking.results)} documents reranked"
    )
    print(f"Tokens consumed: {reranking.total_tokens}")
    print(f"Cost of reranking: {reranking.total_tokens * (0.005 / 1000000)} USD")
    return (
        reranking.results,
        reranking.total_tokens,
        reranking.total_tokens * (0.005 / 1000000),
    )
