"""Read-only context from vision-service (CV pilot); no CV mutations."""

from __future__ import annotations

from typing import Any

import httpx


class VisionServiceError(Exception):
    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class VisionContext:
    def __init__(self, base_url: str, *, timeout_s: float = 30.0) -> None:
        self.base_url = str(base_url or "").rstrip("/")
        self.timeout_s = float(timeout_s)

    async def _get_json(self, path: str, *, params: dict[str, Any] | None = None) -> Any:
        url = f"{self.base_url}{path}"
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                r = await client.get(url, params=params)
        except httpx.RequestError as e:
            raise VisionServiceError(f"vision-service unreachable: {e}") from e
        if r.status_code >= 400:
            raise VisionServiceError(
                f"vision-service GET {path} failed: {r.status_code}",
                status_code=r.status_code,
            )
        try:
            return r.json()
        except Exception as e:
            raise VisionServiceError(f"vision-service returned non-JSON for {path}") from e

    async def ping(self) -> bool:
        try:
            await self._get_json("/v1/demo/info")
            return True
        except VisionServiceError:
            return False

    async def demo_info(self) -> dict[str, Any]:
        data = await self._get_json("/v1/demo/info")
        return data if isinstance(data, dict) else {}

    async def list_candidates(self, *, limit: int = 200, include_merged: bool = False) -> list[dict[str, Any]]:
        data = await self._get_json(
            "/v1/candidates",
            params={
                "limit": int(limit),
                "preview": 3,
                "include_merged": 1 if include_merged else 0,
            },
        )
        cands = data.get("candidates") if isinstance(data, dict) else None
        return [c for c in cands if isinstance(c, dict)] if isinstance(cands, list) else []

    async def candidate_detail(self, candidate_id: str) -> dict[str, Any]:
        cid = str(candidate_id or "").strip()
        data = await self._get_json(f"/v1/candidates/{cid}")
        return data if isinstance(data, dict) else {}

    async def ipcam_status(self) -> dict[str, Any]:
        data = await self._get_json("/v1/ipcam/status")
        return data if isinstance(data, dict) else {}

    async def similar_to(
        self,
        candidate_id: str,
        *,
        min_similarity: float = 0.86,
        limit: int = 8,
        status: str = "",
    ) -> dict[str, Any]:
        cid = str(candidate_id or "").strip()
        data = await self._get_json(
            f"/v1/candidates/{cid}/similar",
            params={
                "min_similarity": float(min_similarity),
                "limit": int(limit),
                "status": str(status or ""),
            },
        )
        return data if isinstance(data, dict) else {}

    async def similar_pairs(
        self,
        *,
        min_similarity: float = 0.86,
        status: str = "unlabeled",
        max_candidates: int = 80,
        max_pairs: int = 40,
    ) -> list[dict[str, Any]]:
        data = await self._get_json(
            "/v1/candidates/similar_pairs",
            params={
                "min_similarity": float(min_similarity),
                "status": str(status or ""),
                "max_candidates": int(max_candidates),
                "max_pairs": int(max_pairs),
            },
        )
        pairs = data.get("pairs") if isinstance(data, dict) else None
        return [p for p in pairs if isinstance(p, dict)] if isinstance(pairs, list) else []


def compact_candidate(c: dict[str, Any]) -> dict[str, Any]:
    lb = c.get("label") if isinstance(c.get("label"), dict) else {}
    return {
        "candidate_id": c.get("candidate_id"),
        "status": c.get("status"),
        "samples_count": c.get("samples_count"),
        "face_samples_count": c.get("face_samples_count"),
        "best_face_score": c.get("best_face_score"),
        "best_match_score": c.get("best_match_score"),
        "last_match_score": c.get("last_match_score"),
        "last_seen_at": c.get("last_seen_at"),
        "source_camera_id": c.get("source_camera_id"),
        "person_id": c.get("person_id"),
        "merged_into": c.get("merged_into"),
        "label": {
            "first_name": lb.get("first_name"),
            "last_name": lb.get("last_name"),
            "job_title": lb.get("job_title"),
        },
        "updated_at": c.get("updated_at"),
    }


def compact_sample(s: dict[str, Any]) -> dict[str, Any]:
    return {
        "sample_id": s.get("sample_id"),
        "timestamp": s.get("timestamp"),
        "camera_id": s.get("camera_id"),
        "score": s.get("score"),
        "face_score": s.get("face_score"),
        "sharpness": s.get("sharpness"),
        "has_face": bool(s.get("face_url")),
    }


def build_analyze_context(
    detail: dict[str, Any],
    *,
    peer_candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    cand = detail.get("candidate") if isinstance(detail.get("candidate"), dict) else {}
    samples = detail.get("samples") if isinstance(detail.get("samples"), list) else []
    best = detail.get("best_samples") if isinstance(detail.get("best_samples"), list) else []
    return {
        "candidate": compact_candidate(cand),
        "samples": [compact_sample(s) for s in samples[:40] if isinstance(s, dict)],
        "best_samples": [compact_sample(s) for s in best[:8] if isinstance(s, dict)],
        "peer_candidates_for_duplicates": [compact_candidate(c) for c in peer_candidates[:80]],
    }


def build_session_context(
    *,
    demo: dict[str, Any],
    ipcam: dict[str, Any],
    candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    sess = ipcam.get("session") if isinstance(ipcam.get("session"), dict) else None
    cfg = ipcam.get("config") if isinstance(ipcam.get("config"), dict) else {}
    active = [c for c in candidates if str(c.get("status") or "") not in {"merged", "rejected"}]
    unlabeled = [c for c in active if str(c.get("status") or "") == "unlabeled"]
    labeled = [c for c in active if str(c.get("status") or "") == "labeled"]
    return {
        "demo_storage": {
            "storage_root": demo.get("storage_root"),
            "candidates_total": demo.get("candidates_total"),
            "candidates_unlabeled": demo.get("candidates_unlabeled"),
            "candidates_labeled": demo.get("candidates_labeled"),
            "candidates_rejected": demo.get("candidates_rejected"),
            "candidates_merged": demo.get("candidates_merged"),
        },
        "ipcam": {
            "connection_state": ipcam.get("connection_state"),
            "last_frame_at": ipcam.get("last_frame_at"),
            "last_error": ipcam.get("last_error"),
            "frames_received": ipcam.get("frames_received"),
            "frames_processed": ipcam.get("frames_processed"),
            "camera_id": cfg.get("camera_id"),
            "camera_name": cfg.get("camera_name"),
            "session": sess,
            "recent_candidates": ipcam.get("recent_candidates") or [],
        },
        "active_candidates_preview": [compact_candidate(c) for c in active[:60]],
        "unlabeled_count": len(unlabeled),
        "labeled_count": len(labeled),
    }


def build_merge_context(
    *,
    candidates: list[dict[str, Any]],
    focus_candidate_id: str | None,
) -> dict[str, Any]:
    active = [
        c
        for c in candidates
        if str(c.get("status") or "") not in {"merged", "rejected"}
        and c.get("candidate_id")
    ]
    focus = str(focus_candidate_id or "").strip() or None
    peers = active
    if focus:
        peers = [c for c in active if str(c.get("candidate_id")) != focus]
    return {
        "focus_candidate_id": focus,
        "candidates": [compact_candidate(c) for c in active[:100]],
        "comparison_pool": [compact_candidate(c) for c in peers[:80]],
    }
