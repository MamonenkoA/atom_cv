import pytest
from app.analyze_post import finalize_analysis
from app.schemas import AnalyzeCandidateResponseV1
from pydantic import ValidationError


def test_analyze_response_valid():
    obj = AnalyzeCandidateResponseV1(
        candidate_id="cand_x",
        updated_at="2026-05-20T12:00:00Z",
        priority="high",
        quality="poor",
        suggested_action="collect_more",
        possible_duplicates=["cand_y"],
        confidence=0.72,
        reason="Мало face samples",
    )
    assert obj.schema_version == "1.0"


def test_analyze_response_rejects_bad_priority():
    with pytest.raises(ValidationError):
        AnalyzeCandidateResponseV1(
            candidate_id="cand_x",
            updated_at="t",
            priority="urgent",  # type: ignore[arg-type]
            quality="good",
            suggested_action="review",
            confidence=0.5,
            reason="x",
        )


def test_finalize_forces_review_when_low_confidence():
    out = finalize_analysis(
        {
            "priority": "low",
            "quality": "good",
            "suggested_action": "label",
            "possible_duplicates": ["cand_other", "fake"],
            "confidence": 0.3,
            "reason": "test",
        },
        candidate_id="cand_a",
        updated_at="t1",
        valid_peer_ids={"cand_other"},
    )
    assert out.suggested_action == "review"
    assert out.possible_duplicates == ["cand_other"]
    assert out.confidence == 0.3
