"""Deterministic analyze when Ollama fails or returns invalid JSON."""

from __future__ import annotations

from typing import Any

from app.schemas import AnalyzeCandidateResponseV1


def _f(v: Any) -> float | None:
    if v is None:
        return None
    try:
        x = float(v)
        return x if x == x else None
    except (TypeError, ValueError):
        return None


def _i(v: Any) -> int:
    try:
        return max(0, int(v or 0))
    except (TypeError, ValueError):
        return 0


def heuristic_analyze(
    *,
    candidate_id: str,
    updated_at: str,
    ctx: dict[str, Any],
    valid_peer_ids: set[str],
) -> AnalyzeCandidateResponseV1:
    cand = ctx.get("candidate") if isinstance(ctx.get("candidate"), dict) else {}
    status = str(cand.get("status") or "unlabeled").lower()
    samples_count = _i(cand.get("samples_count"))
    face_count = _i(cand.get("face_samples_count"))
    face_ratio = (face_count / samples_count) if samples_count > 0 else 0.0
    best_face = _f(cand.get("best_face_score"))

    peers = ctx.get("peer_candidates_for_duplicates")
    if not isinstance(peers, list):
        peers = []

    dup_ids: list[str] = []
    max_peer_match = 0.0
    for p in peers:
        if not isinstance(p, dict):
            continue
        pid = str(p.get("candidate_id") or "").strip()
        if not pid or pid == candidate_id or pid not in valid_peer_ids:
            continue
        pm = _f(p.get("best_match_score")) or _f(p.get("last_match_score")) or 0.0
        if pm > max_peer_match:
            max_peer_match = pm
        if pm >= 0.82:
            dup_ids.append(pid)

    dup_ids = list(dict.fromkeys(dup_ids))[:6]

    if status in {"rejected", "merged"}:
        return AnalyzeCandidateResponseV1(
            candidate_id=candidate_id,
            updated_at=updated_at,
            priority="low",
            quality="poor" if samples_count <= 1 else "medium",
            suggested_action="ignore",
            possible_duplicates=[],
            confidence=0.9,
            reason="Кандидат уже отклонён или объединён.",
            fallback=True,
        )

    if samples_count <= 1:
        quality = "poor"
        priority = "high"
        action = "collect_more" if status == "unlabeled" else "review"
        conf = 0.75
        reason = "Слишком мало снимков для уверенной разметки."
    elif face_ratio < 0.25 or (best_face is not None and best_face < 0.4):
        quality = "poor"
        priority = "high"
        action = "collect_more"
        conf = 0.72
        reason = "Низкое качество лиц или мало face-crops."
    elif samples_count >= 4 and face_ratio >= 0.5 and (best_face is None or best_face >= 0.55):
        quality = "good"
        priority = "low"
        action = "label" if status == "unlabeled" else "review"
        conf = 0.8
        reason = "Достаточно качественных снимков."
    else:
        quality = "medium"
        priority = "medium"
        action = "label" if status == "unlabeled" else "review"
        conf = 0.65
        reason = "Средний набор — нужна быстрая проверка оператором."

    if dup_ids or max_peer_match >= 0.82:
        action = "merge"
        priority = "high"
        conf = max(conf, 0.78)
        reason = "Высокое сходство с другим кандидатом — проверьте дубликат."

    if conf < 0.5:
        action = "review"

    return AnalyzeCandidateResponseV1(
        candidate_id=candidate_id,
        updated_at=updated_at,
        priority=priority,
        quality=quality,
        suggested_action=action,
        possible_duplicates=dup_ids,
        confidence=min(1.0, max(0.0, conf)),
        reason=reason,
        fallback=True,
    )
