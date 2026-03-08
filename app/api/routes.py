"""API route handlers for semantic search, cache stats, and cache management."""

import json
import logging

from fastapi import APIRouter, Request

from app.schemas.models import (
    CacheDeleteResponse,
    CacheStatsResponse,
    QueryRequest,
    QueryResponse,
    SearchResult,
)

logger = logging.getLogger(__name__)
router = APIRouter()


def format_results(search_results: list) -> str:
    """Format search results into a readable string."""
    formatted = []
    for r in search_results:
        if isinstance(r, SearchResult):
            r = r.model_dump()
        formatted.append(
            f"[{r['newsgroup_label']}] (score: {r['similarity_score']}) {r['text']}"
        )
    return "\n\n".join(formatted)


@router.post("/query", response_model=QueryResponse)
async def query(request: Request, body: QueryRequest) -> QueryResponse:
    """Semantic search with cluster-aware cache lookup."""
    embedder = request.app.state.embedder
    gmm = request.app.state.gmm
    chroma = request.app.state.chroma
    cache = request.app.state.cache

    query_text = body.query.strip().lower()
    logger.info(f"POST /query — '{query_text[:50]}'")

    query_embedding = embedder.embed_single(query_text)
    cluster_probs = gmm.predict_single(query_embedding)
    dominant_cluster = int(cluster_probs.argmax())

    # Cache lookup
    cached_result, similarity_score, matched_query = cache.lookup(
        query_embedding=query_embedding, cluster_probs=cluster_probs
    )

    if cached_result is not None:
        return QueryResponse(
            query=query_text, cache_hit=True,
            matched_query=matched_query, similarity_score=similarity_score,
            result=cached_result, dominant_cluster=dominant_cluster,
        )

    # Cache miss — query ChromaDB
    search_results = chroma.search(
        query_embedding=query_embedding, top_k=request.app.state.top_k
    )

    result_string = format_results(search_results)

    # Store formatted string in cache
    cache.store(
        query=query_text, embedding=query_embedding,
        result=result_string, cluster_probs=cluster_probs,
    )

    return QueryResponse(
        query=query_text, cache_hit=False,
        matched_query=None, similarity_score=None,
        result=result_string, dominant_cluster=dominant_cluster,
    )


@router.get("/cache/stats", response_model=CacheStatsResponse)
async def get_cache_stats(request: Request) -> CacheStatsResponse:
    stats = request.app.state.cache.get_stats()
    return CacheStatsResponse(**stats)


@router.delete("/cache", response_model=CacheDeleteResponse)
async def delete_cache(request: Request) -> CacheDeleteResponse:
    entries_removed = request.app.state.cache.flush()
    return CacheDeleteResponse(message="Cache cleared successfully", entries_removed=entries_removed)