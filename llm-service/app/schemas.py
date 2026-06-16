"""Strict JSON contracts for LLM assistant responses (v1)."""

from typing import Literal

from pydantic import BaseModel, Field


class LLMErrorResponseV1(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    error: str
    detail: str | None = None


class AnalyzeCandidateRequest(BaseModel):
    candidate_id: str = Field(..., min_length=1)
    force_refresh: bool = Field(False, description="Bypass cache and call Ollama again")


class AnalyzeCandidateResponseV1(BaseModel):
    """Fixed operator contract for /analyze-candidate."""

    schema_version: Literal["1.0"] = "1.0"
    candidate_id: str
    updated_at: str = Field(..., description="Candidate revision used for cache key")
    priority: Literal["high", "medium", "low"]
    quality: Literal["good", "medium", "poor"]
    suggested_action: Literal["review", "label", "collect_more", "merge", "ignore"]
    possible_duplicates: list[str] = Field(default_factory=list, max_length=8)
    confidence: float = Field(..., ge=0.0, le=1.0)
    reason: str = Field(..., max_length=500)
    from_cache: bool = False
    fallback: bool = Field(False, description="True when heuristic fallback was used instead of LLM")


class AnalyzeUnlabeledRequest(BaseModel):
    force_refresh: bool = False
    limit: int = Field(80, ge=1, le=200)


class AnalyzeBatchItemErrorV1(BaseModel):
    candidate_id: str
    error: str


class AnalyzeUnlabeledResponseV1(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    results: list[AnalyzeCandidateResponseV1] = Field(default_factory=list)
    total_unlabeled: int = Field(0, ge=0)
    analyzed: int = Field(0, ge=0)
    from_cache: int = Field(0, ge=0)
    failed: int = Field(0, ge=0)
    errors: list[AnalyzeBatchItemErrorV1] = Field(default_factory=list)


class GroupSimilarRequest(BaseModel):
    status: Literal["unlabeled", "all_active"] = "unlabeled"
    limit: int = Field(80, ge=10, le=120)
    min_similarity: float = Field(0.86, ge=0.75, le=0.98)
    use_analyze_cache: bool = Field(False, description="Устарело; группы только по CV-эмбеддингам")


class FindSimilarRequest(BaseModel):
    candidate_id: str = Field(..., min_length=1)
    min_similarity: float = Field(0.86, ge=0.75, le=0.98)
    limit: int = Field(6, ge=1, le=12)
    status: str = Field("", description="Пусто = все статусы; unlabeled = только без подписи")


class SimilarMatchV1(BaseModel):
    candidate_id: str
    similarity: float = Field(..., ge=0.0, le=1.0)
    preview_url: str | None = None
    samples_count: int = Field(0, ge=0)
    status: str = "unlabeled"


class FindSimilarResponseV1(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    candidate_id: str
    min_similarity: float
    matches: list[SimilarMatchV1] = Field(default_factory=list)
    operator_hint: str = Field(..., max_length=400)


class SimilarGroupV1(BaseModel):
    group_id: str
    candidate_ids: list[str] = Field(..., min_length=2, max_length=12)
    confidence: float = Field(..., ge=0.0, le=1.0)
    reason: str = Field(..., max_length=400)
    primary_candidate_id: str = Field(..., description="Рекомендуемый dst при слиянии")


class GroupSimilarResponseV1(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    groups: list[SimilarGroupV1] = Field(default_factory=list, max_length=40)
    ungrouped: list[str] = Field(default_factory=list, max_length=150)
    operator_hint: str = Field(..., max_length=500)
    pairs_found: int = Field(0, ge=0, description="Число связей до кластеризации")
    fallback: bool = False


class SummarizeSessionRequest(BaseModel):
    camera_id: str | None = Field(None, description="Optional; active camera session is used when omitted")


class SessionHighlightV1(BaseModel):
    kind: Literal["success", "warning", "info"]
    message: str = Field(..., max_length=300)


class CandidateToReviewV1(BaseModel):
    candidate_id: str
    reason: str = Field(..., max_length=300)
    priority: Literal["high", "medium", "low"]


class SummarizeSessionResponseV1(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    session_id: str | None = None
    camera_id: str | None = None
    summary: str = Field(..., max_length=800)
    highlights: list[SessionHighlightV1] = Field(default_factory=list, max_length=8)
    candidates_to_review: list[CandidateToReviewV1] = Field(default_factory=list, max_length=12)
    operator_next_steps: list[str] = Field(default_factory=list, max_length=6)


class SuggestMergeRequest(BaseModel):
    candidate_id: str | None = Field(
        None,
        description="Focus merges on this candidate; omit to scan the whole active pool",
    )
    limit: int = Field(12, ge=1, le=40)


class MergeSuggestionV1(BaseModel):
    src_candidate_id: str
    dst_candidate_id: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    reason: str = Field(..., max_length=400)


class SuggestMergeResponseV1(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    focus_candidate_id: str | None = None
    merge_suggestions: list[MergeSuggestionV1] = Field(default_factory=list, max_length=20)
    operator_hint: str = Field(..., max_length=500)


class HealthResponseV1(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    status: Literal["ok", "degraded"]
    ollama_reachable: bool
    vision_service_reachable: bool
    model: str
    vision_service_url: str
