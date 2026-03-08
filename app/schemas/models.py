"""Pydantic request/response models for the semantic search API."""

from typing import List, Optional
from pydantic import BaseModel, field_validator


class QueryRequest(BaseModel):
    query: str

    @field_validator("query")
    @classmethod
    def query_must_not_be_empty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Query cannot be empty")
        return stripped


class SearchResult(BaseModel):
    doc_id: str
    text: str
    similarity_score: float
    newsgroup_label: str
    dominant_cluster: int


class QueryResponse(BaseModel):
    query: str
    cache_hit: bool
    matched_query: Optional[str] = None
    similarity_score: Optional[float] = None
    result: str
    dominant_cluster: int


class CacheStatsResponse(BaseModel):
    total_entries: int
    hit_count: int
    miss_count: int
    hit_rate: float


class CacheDeleteResponse(BaseModel):
    message: str
    entries_removed: int