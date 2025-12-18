from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field, HttpUrl


class Assessment(BaseModel):
    """Represents a single SHL assessment in the catalog."""

    id: str = Field(
        ...,
        description="Stable identifier for the assessment, typically the URL slug.",
    )
    name: str = Field(..., description="Human readable assessment name.")
    url: HttpUrl = Field(
        ...,
        description="Public URL for the assessment in the SHL product catalog.",
    )
    test_type: Optional[str] = Field(
        None,
        description="High-level test type, e.g. 'K' (Knowledge & Skills) or 'P' (Personality & Behavior).",
    )
    category: Optional[str] = Field(
        None,
        description="Broader category or family of the assessment.",
    )
    description: Optional[str] = Field(
        None,
        description="Short description or summary text for the assessment.",
    )
    source: Optional[str] = Field(
        None,
        description="Where this assessment entry was ingested from, e.g. 'crawl'.",
    )


class Recommendation(BaseModel):
    """Single recommendation with similarity score."""

    assessment: Assessment
    score: float = Field(
        ...,
        description="Similarity score between 0 and 1 (higher is more relevant).",
    )


class RecommendRequest(BaseModel):
    """Payload for the /recommend endpoint."""

    query: str = Field(
        ...,
        min_length=3,
        description="Natural language query, job description text, or URL to a JD.",
    )
    top_k: int = Field(
        10,
        ge=1,
        le=10,
        description="Number of recommendations to return (between 1 and 10).",
    )


class RecommendResponse(BaseModel):
    """Response schema for the /recommend endpoint."""

    query: str
    results: List[Recommendation]


__all__ = ["Assessment", "Recommendation", "RecommendRequest", "RecommendResponse"]


