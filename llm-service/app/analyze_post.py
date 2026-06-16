"""Post-process LLM/heuristic analyze output for stable operator contract."""

from __future__ import annotations

from app.schemas import AnalyzeCandidateResponseV1

_PRIORITY = {"high", "medium", "low"}
_QUALITY = {"good", "medium", "poor"}
_ACTION = {"review", "label", "collect_more", "merge", "ignore"}


def finalize_analysis(
    raw: dict,
    *,
    candidate_id: str,
    updated_at: str,
    valid_peer_ids: set[str],
    from_cache: bool = False,
    fallback: bool = False,
) -> AnalyzeCandidateResponseV1:
    priority = str(raw.get("priority") or "medium").lower()
    if priority not in _PRIORITY:
        priority = "medium"

    quality = str(raw.get("quality") or "medium").lower()
    if quality not in _QUALITY:
        quality = "medium"

    action = str(raw.get("suggested_action") or "review").lower()
    if action not in _ACTION:
        action = "review"

    dups_raw = raw.get("possible_duplicates")
    dups: list[str] = []
    if isinstance(dups_raw, list):
        for x in dups_raw:
            pid = str(x).strip()
            if pid and pid in valid_peer_ids and pid != candidate_id and pid not in dups:
                dups.append(pid)

    try:
        conf = float(raw.get("confidence", 0.5))
    except (TypeError, ValueError):
        conf = 0.5
    conf = min(1.0, max(0.0, conf))

    if conf < 0.5:
        action = "review"

    reason = str(raw.get("reason") or "").strip() or "Требуется ручная проверка."
    if len(reason) > 500:
        reason = reason[:497] + "..."

    return AnalyzeCandidateResponseV1(
        candidate_id=candidate_id,
        updated_at=updated_at,
        priority=priority,  # type: ignore[arg-type]
        quality=quality,  # type: ignore[arg-type]
        suggested_action=action,  # type: ignore[arg-type]
        possible_duplicates=dups[:8],
        confidence=conf,
        reason=reason,
        from_cache=from_cache,
        fallback=fallback,
    )
