from __future__ import annotations

import json
import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.analyze_service import AnalyzeService
from app.cache import AnalyzeCache
from app.cv_context import (
    VisionContext,
    VisionServiceError,
    build_merge_context,
    build_session_context,
)
from app.find_similar import FindSimilarService
from app.group_similar import GroupSimilarService
from app.llm_log import AnalyzeLogger
from app.ollama_client import OllamaClient, OllamaError
from app.prompts import SYSTEM_JSON_ONLY, suggest_merge_user, summarize_session_user
from app.schemas import (
    AnalyzeCandidateRequest,
    AnalyzeCandidateResponseV1,
    AnalyzeUnlabeledRequest,
    AnalyzeUnlabeledResponseV1,
    FindSimilarRequest,
    FindSimilarResponseV1,
    GroupSimilarRequest,
    GroupSimilarResponseV1,
    HealthResponseV1,
    LLMErrorResponseV1,
    SuggestMergeRequest,
    SuggestMergeResponseV1,
    SummarizeSessionRequest,
    SummarizeSessionResponseV1,
)

_DATA_DIR = Path(__file__).resolve().parents[1] / "data"
VISION_URL = os.environ.get("VISION_SERVICE_URL", "http://127.0.0.1:8002").rstrip("/")
CORS_ORIGINS = [
    x.strip()
    for x in (os.environ.get("LLM_CORS_ORIGINS") or "http://127.0.0.1:8002,http://localhost:8002").split(",")
    if x.strip()
]
_MAX_RETRIES = int(os.environ.get("OLLAMA_JSON_RETRIES", "2") or 2)

app = FastAPI(
    title="AtomAI LLM Assistant",
    description="Local Ollama layer for candidate review and session analytics (read-only over vision-service).",
    version="1.1.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_vision = VisionContext(VISION_URL)
_ollama = OllamaClient()
_cache = AnalyzeCache(_DATA_DIR / "analyze_cache.json")
_logger = AnalyzeLogger(_DATA_DIR / "logs")
_analyze = AnalyzeService(_vision, _ollama, _cache, _logger, max_retries=_MAX_RETRIES)
_group = GroupSimilarService(_vision, _logger)
_find_similar = FindSimilarService(_vision, _logger)


def _err(status: int, error: str, detail: str | None = None) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content=LLMErrorResponseV1(error=error, detail=detail).model_dump(),
    )


@app.get("/health", response_model=HealthResponseV1)
async def health():
    ollama_ok = await _ollama.ping()
    vision_ok = await _vision.ping()
    status = "ok" if (ollama_ok and vision_ok) else "degraded"
    return HealthResponseV1(
        status=status,
        ollama_reachable=ollama_ok,
        vision_service_reachable=vision_ok,
        model=_ollama.model,
        vision_service_url=VISION_URL,
    )


@app.post(
    "/analyze-candidate",
    response_model=AnalyzeCandidateResponseV1,
    responses={404: {"model": LLMErrorResponseV1}, 502: {"model": LLMErrorResponseV1}, 503: {"model": LLMErrorResponseV1}},
)
async def analyze_candidate(body: AnalyzeCandidateRequest):
    cid = str(body.candidate_id).strip()
    try:
        return await _analyze.analyze_one(cid, force_refresh=bool(body.force_refresh))
    except ValueError as e:
        if str(e).startswith("candidate_not_found"):
            return _err(404, "candidate_not_found", str(e))
        return _err(400, "bad_request", str(e))
    except VisionServiceError as e:
        code = 502 if e.status_code is None else min(502, max(400, int(e.status_code)))
        return _err(code, "vision_service_error", str(e))


@app.post(
    "/analyze-unlabeled",
    response_model=AnalyzeUnlabeledResponseV1,
    responses={502: {"model": LLMErrorResponseV1}},
)
async def analyze_unlabeled(body: AnalyzeUnlabeledRequest = AnalyzeUnlabeledRequest()):
    try:
        return await _analyze.analyze_unlabeled(
            force_refresh=bool(body.force_refresh),
            limit=int(body.limit),
        )
    except VisionServiceError as e:
        return _err(502, "vision_service_error", str(e))


@app.post(
    "/group-similar",
    response_model=GroupSimilarResponseV1,
    responses={502: {"model": LLMErrorResponseV1}, 503: {"model": LLMErrorResponseV1}},
)
async def group_similar(body: GroupSimilarRequest = GroupSimilarRequest()):
    try:
        return await _group.group(
            status=str(body.status),
            limit=int(body.limit),
            min_similarity=float(body.min_similarity),
            use_analyze_cache=bool(body.use_analyze_cache),
        )
    except VisionServiceError as e:
        return _err(502, "vision_service_error", str(e))


@app.post(
    "/find-similar",
    response_model=FindSimilarResponseV1,
    responses={404: {"model": LLMErrorResponseV1}, 502: {"model": LLMErrorResponseV1}},
)
async def find_similar(body: FindSimilarRequest):
    try:
        return await _find_similar.find(body)
    except VisionServiceError as e:
        code = 404 if e.status_code == 404 else 502
        return _err(code, "vision_service_error", str(e))


@app.post(
    "/summarize-session",
    response_model=SummarizeSessionResponseV1,
    responses={502: {"model": LLMErrorResponseV1}, 503: {"model": LLMErrorResponseV1}},
)
async def summarize_session(body: SummarizeSessionRequest = SummarizeSessionRequest()):
    try:
        demo = await _vision.demo_info()
        ipcam = await _vision.ipcam_status()
        candidates = await _vision.list_candidates(limit=200, include_merged=False)
        if body.camera_id:
            want = str(body.camera_id).strip()
            cfg = ipcam.get("config") if isinstance(ipcam.get("config"), dict) else {}
            if str(cfg.get("camera_id") or "") != want:
                ipcam = {**ipcam, "note": f"requested camera_id={want}, active={cfg.get('camera_id')}"}
        ctx = build_session_context(demo=demo, ipcam=ipcam, candidates=candidates)
        ctx_json = json.dumps(ctx, ensure_ascii=False)
        out = await _ollama.generate_json(
            system=SYSTEM_JSON_ONLY,
            user=summarize_session_user(ctx_json),
            schema_model=SummarizeSessionResponseV1,
            temperature=0.0,
        )
        sess = ipcam.get("session") if isinstance(ipcam.get("session"), dict) else {}
        cfg = ipcam.get("config") if isinstance(ipcam.get("config"), dict) else {}
        sid = out.session_id or (str(sess.get("session_id")) if sess.get("session_id") else None)
        cam = out.camera_id or (str(cfg.get("camera_id")) if cfg.get("camera_id") else None)
        if sid != out.session_id or cam != out.camera_id:
            out = out.model_copy(update={"session_id": sid, "camera_id": cam})
        return out
    except VisionServiceError as e:
        return _err(502, "vision_service_error", str(e))
    except OllamaError as e:
        return _err(503, "ollama_error", str(e))


@app.post(
    "/suggest-merge",
    response_model=SuggestMergeResponseV1,
    responses={400: {"model": LLMErrorResponseV1}, 502: {"model": LLMErrorResponseV1}, 503: {"model": LLMErrorResponseV1}},
)
async def suggest_merge(body: SuggestMergeRequest):
    focus = str(body.candidate_id).strip() if body.candidate_id else None
    try:
        if focus:
            detail = await _vision.candidate_detail(focus)
            cand = detail.get("candidate") if isinstance(detail.get("candidate"), dict) else None
            if not cand:
                return _err(404, "candidate_not_found", f"No candidate {focus}")
        candidates = await _vision.list_candidates(limit=200, include_merged=False)
        ctx = build_merge_context(candidates=candidates, focus_candidate_id=focus)
        ctx_json = json.dumps(ctx, ensure_ascii=False)
        out = await _ollama.generate_json(
            system=SYSTEM_JSON_ONLY,
            user=suggest_merge_user(ctx_json),
            schema_model=SuggestMergeResponseV1,
            temperature=0.0,
        )
        valid_ids = {str(c.get("candidate_id")) for c in candidates if c.get("candidate_id")}
        cleaned = []
        for s in out.merge_suggestions[: int(body.limit)]:
            if s.src_candidate_id not in valid_ids or s.dst_candidate_id not in valid_ids:
                continue
            if s.src_candidate_id == s.dst_candidate_id:
                continue
            cleaned.append(s)
        focus_out = focus or out.focus_candidate_id
        return out.model_copy(update={"focus_candidate_id": focus_out, "merge_suggestions": cleaned})
    except VisionServiceError as e:
        return _err(502, "vision_service_error", str(e))
    except OllamaError as e:
        return _err(503, "ollama_error", str(e))
