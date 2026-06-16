"""/v1/candidates endpoints: list, detail, similar, label, promote, status,
merge, export (JSON/CSV), delete, plus /v1/demo/info."""
from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from fastapi import APIRouter, Depends, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse

from app.candidates import CandidateStore
from app.common import DATA_DIR, iso_now
from app.identity import IdentityStore
from app.runtime import get_candidates, get_store
from app.schemas import (
    CandidateDetailResponseV1,
    CandidateLabelV1,
    CandidateListResponseV1,
    CandidatePromoteResponseV1,
    CandidateSampleV1,
    CandidateSimilarPairsResponseV1,
    CandidateSimilarResponseV1,
    CandidateV1,
    DemoInfoV1,
    ErrorResponseV1,
    ExportResponseV1,
    ExportRowV1,
    PersonV1,
    SimilarCandidateItemV1,
    SimilarPairV1,
)

router = APIRouter()


def _candidate_to_v1(store: CandidateStore, r, *, preview: int = 5) -> CandidateV1:
    samples_all = store.list_samples(r.candidate_id)
    samples_preview = samples_all[: int(max(0, preview))]
    face_count = sum(1 for s in samples_all if s.face_rel_path)
    return CandidateV1(
        candidate_id=r.candidate_id,
        status=str(r.status),
        created_at=r.created_at,
        updated_at=r.updated_at,
        samples_count=len(samples_all),
        face_samples_count=int(face_count),
        person_samples_count=len(samples_all),
        best_face_score=r.best_face_score,
        best_match_score=getattr(r, "best_match_score", None),
        last_match_score=getattr(r, "last_match_score", None),
        last_seen_at=getattr(r, "last_seen_at", None),
        source_camera_id=r.source_camera_id,
        person_id=getattr(r, "person_id", None),
        merged_into=r.merged_into,
        label=(
            CandidateLabelV1(first_name=r.first_name, last_name=r.last_name, job_title=r.job_title)
            if (r.first_name or r.last_name or r.job_title)
            else None
        ),
        preview_urls=[f"/v1/candidates/samples/{s.sample_id}?kind=person" for s in samples_preview],
    )


@router.get("/v1/candidates", response_model=CandidateListResponseV1)
def list_candidates_v1(
    store: Annotated[CandidateStore, Depends(get_candidates)],
    include_merged: int = 0,
    limit: int = 200,
    preview: int = 5,
):
    inc = bool(int(include_merged))
    lim = max(1, min(2000, int(limit)))
    prv = max(0, min(12, int(preview)))
    out: list[CandidateV1] = []
    for r in store.list_candidates(include_merged=inc)[:lim]:
        out.append(_candidate_to_v1(store, r, preview=prv))
    return CandidateListResponseV1(candidates=out)


@router.get("/v1/candidates/similar_pairs", response_model=CandidateSimilarPairsResponseV1)
def candidate_similar_pairs_v1(
    store: Annotated[CandidateStore, Depends(get_candidates)],
    min_similarity: float = 0.86,
    status: str = "unlabeled",
    max_candidates: int = 80,
    max_pairs: int = 40,
):
    ms = max(0.5, min(0.99, float(min_similarity)))
    st = str(status or "").strip().lower() or None
    raw = store.list_similar_pairs(
        min_similarity=ms,
        status_filter=st,
        max_candidates=max(2, min(120, int(max_candidates))),
        max_pairs=max(0, min(80, int(max_pairs))),
    )
    pairs = [
        SimilarPairV1(candidate_id_a=a, candidate_id_b=b, similarity=float(sim))
        for a, b, sim in raw
    ]
    return CandidateSimilarPairsResponseV1(min_similarity=ms, pairs=pairs)


@router.get("/v1/candidates/{candidate_id}", response_model=CandidateDetailResponseV1)
def candidate_detail_v1(
    store: Annotated[CandidateStore, Depends(get_candidates)],
    candidate_id: str,
):
    cid = str(candidate_id or "").strip()
    rec = store.get(cid)
    if rec is None:
        raise HTTPException(status_code=404, detail="candidate not found")
    samples = store.list_samples(cid)
    sample_models = [
        CandidateSampleV1(
            sample_id=s.sample_id,
            candidate_id=s.candidate_id,
            timestamp=s.timestamp,
            camera_id=s.camera_id,
            person_url=f"/v1/candidates/samples/{s.sample_id}?kind=person",
            face_url=(f"/v1/candidates/samples/{s.sample_id}?kind=face" if s.face_rel_path else None),
            score=float(s.score),
            face_score=s.face_score,
            sharpness=s.sharpness,
        )
        for s in samples
    ]
    cand = _candidate_to_v1(store, rec, preview=5)
    return CandidateDetailResponseV1(candidate=cand, best_samples=sample_models[:5], samples=sample_models)


@router.get("/v1/candidates/{candidate_id}/similar", response_model=CandidateSimilarResponseV1)
def candidate_similar_v1(
    store: Annotated[CandidateStore, Depends(get_candidates)],
    candidate_id: str,
    min_similarity: float = 0.86,
    limit: int = 8,
    status: str = "",
):
    cid = str(candidate_id or "").strip()
    rec = store.get(cid)
    if rec is None:
        raise HTTPException(status_code=404, detail="candidate not found")
    ms = max(0.5, min(0.99, float(min_similarity)))
    lim = max(1, min(20, int(limit)))
    st = str(status or "").strip().lower() or None
    hits = store.find_similar_to(cid, min_similarity=ms, limit=lim, status_filter=st)
    similar: list[SimilarCandidateItemV1] = []
    for r, sim in hits:
        previews = store.list_samples(r.candidate_id, limit=1)
        prev = f"/v1/candidates/samples/{previews[0].sample_id}?kind=person" if previews else None
        similar.append(
            SimilarCandidateItemV1(
                candidate_id=r.candidate_id,
                similarity=float(sim),
                status=str(r.status),
                samples_count=len(store.list_samples(r.candidate_id)),
                preview_url=prev,
            )
        )
    return CandidateSimilarResponseV1(candidate_id=cid, min_similarity=ms, similar=similar)


@router.get("/v1/candidates/samples/{sample_id}")
def get_candidate_sample_v1(
    store: Annotated[CandidateStore, Depends(get_candidates)],
    sample_id: str,
    kind: Literal["person", "face"] = "person",
):
    s = store.get_sample(sample_id)
    if s is None:
        raise HTTPException(status_code=404, detail="sample not found")
    rp = s.person_rel_path if kind == "person" else (s.face_rel_path or "")
    if not rp:
        raise HTTPException(status_code=404, detail="sample not found")
    p = (DATA_DIR / Path(rp)).resolve()
    root = (DATA_DIR / "collected_people").resolve()
    if root not in p.parents:
        raise HTTPException(status_code=404, detail="sample not found")
    if not p.is_file():
        raise HTTPException(status_code=404, detail="sample file missing")
    return FileResponse(p, media_type="image/webp")


@router.post(
    "/v1/candidates/{candidate_id}/label",
    response_model=CandidateV1,
    responses={400: {"model": ErrorResponseV1}, 503: {"model": ErrorResponseV1}},
)
def label_candidate_v1(
    store: Annotated[CandidateStore, Depends(get_candidates)],
    id_store: Annotated[IdentityStore, Depends(get_store)],
    candidate_id: str,
    first_name: str = Form("", description="First name"),
    last_name: str = Form("", description="Last name"),
    job_title: str = Form("", description="Job title"),
    updated_at: str = Form("", description="Optional ISO timestamp"),
):
    cid = str(candidate_id or "").strip()
    ts = str(updated_at or "").strip() or iso_now()
    rec = store.set_label(cid, first_name=first_name, last_name=last_name, job_title=job_title, updated_at=ts)
    if rec is None:
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(error="bad_request", detail="candidate_id not found").model_dump(),
        )
    st = str(rec.status or "").lower()
    pid_existing = str(rec.person_id or "").strip()
    lbl = f"{str(rec.first_name or '').strip()} {str(rec.last_name or '').strip()}".strip()
    if not pid_existing and lbl and st not in {"merged", "rejected"}:
        mat = np.asarray(rec.embeddings, dtype=np.float32)
        if mat.size > 0 and mat.ndim == 2 and mat.shape[0] >= 1:
            try:
                embs = [mat[i].astype(np.float32) for i in range(mat.shape[0])]
                person = id_store.enroll_many(embs, label=lbl, person_id=None)
                linked = store.link_person_id(cid, person_id=person.person_id, updated_at=iso_now())
                if linked is not None:
                    rec = linked
            except Exception:
                pass
    return _candidate_to_v1(store, rec, preview=5)


@router.post(
    "/v1/candidates/{candidate_id}/promote_to_person",
    response_model=CandidatePromoteResponseV1,
    responses={400: {"model": ErrorResponseV1}, 503: {"model": ErrorResponseV1}},
)
def promote_candidate_to_person_v1(
    candidates: Annotated[CandidateStore, Depends(get_candidates)],
    id_store: Annotated[IdentityStore, Depends(get_store)],
    candidate_id: str,
    target_person_id: str = Form("", description="Если задан — добавить эмбеддинги к существующему person_id"),
    display_label: str = Form(
        "",
        description="Подпись нового человека; если пусто — берутся first/last из кандидата",
    ),
):
    cid = str(candidate_id or "").strip()
    rec = candidates.get(cid)
    if rec is None:
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(error="bad_request", detail="candidate not found").model_dump(),
        )
    st = str(rec.status or "").lower()
    if st in {"merged", "rejected"}:
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(
                error="bad_request",
                detail="cannot promote merged or rejected candidate",
            ).model_dump(),
        )
    mat = np.asarray(rec.embeddings, dtype=np.float32)
    if mat.size == 0 or mat.ndim != 2 or mat.shape[0] < 1:
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(error="bad_request", detail="candidate has no embeddings").model_dump(),
        )
    embs = [mat[i].astype(np.float32) for i in range(mat.shape[0])]
    tid = str(target_person_id or "").strip()
    if tid:
        if id_store.get(tid) is None:
            return JSONResponse(
                status_code=400,
                content=ErrorResponseV1(error="bad_request", detail="target_person_id not found").model_dump(),
            )
        person = id_store.enroll_many(embs, person_id=tid, label=None)
    else:
        lbl = str(display_label or "").strip()
        if not lbl:
            fn = (rec.first_name or "").strip()
            ln = (rec.last_name or "").strip()
            lbl = f"{fn} {ln}".strip()
        if not lbl:
            return JSONResponse(
                status_code=400,
                content=ErrorResponseV1(
                    error="bad_request",
                    detail="Укажите имя и фамилию (Save label) или display_label, либо target_person_id для существующего человека",
                ).model_dump(),
            )
        person = id_store.enroll_many(embs, label=lbl, person_id=None)
    ts = iso_now()
    linked = candidates.link_person_id(cid, person_id=person.person_id, updated_at=ts)
    if linked is None:
        return JSONResponse(
            status_code=503,
            content=ErrorResponseV1(error="internal_error", detail="failed to link candidate").model_dump(),
        )
    pv = PersonV1(person_id=person.person_id, label=person.label, sample_count=int(person.embeddings.shape[0]))
    return CandidatePromoteResponseV1(person=pv, candidate=_candidate_to_v1(candidates, linked, preview=5))


@router.post(
    "/v1/candidates/{candidate_id}/status",
    response_model=CandidateV1,
    responses={400: {"model": ErrorResponseV1}, 503: {"model": ErrorResponseV1}},
)
def set_candidate_status_v1(
    store: Annotated[CandidateStore, Depends(get_candidates)],
    candidate_id: str,
    status: Literal["unlabeled", "labeled", "rejected"] = Form(...),
    updated_at: str = Form("", description="Optional ISO timestamp"),
):
    cid = str(candidate_id or "").strip()
    ts = str(updated_at or "").strip() or iso_now()
    rec = store.set_status(cid, status=str(status), updated_at=ts)
    if rec is None:
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(error="bad_request", detail="candidate_id not found").model_dump(),
        )
    return _candidate_to_v1(store, rec, preview=5)


@router.post(
    "/v1/candidates/merge",
    response_model=CandidateV1,
    responses={400: {"model": ErrorResponseV1}, 503: {"model": ErrorResponseV1}},
)
def merge_candidates_v1(
    store: Annotated[CandidateStore, Depends(get_candidates)],
    src_candidate_id: str = Form(..., description="Candidate A (source)"),
    dst_candidate_id: str = Form(..., description="Candidate B (destination)"),
    updated_at: str = Form("", description="Optional ISO timestamp"),
):
    ts = str(updated_at or "").strip() or iso_now()
    rec = store.merge(src_candidate_id=src_candidate_id, dst_candidate_id=dst_candidate_id, updated_at=ts)
    if rec is None:
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(error="bad_request", detail="merge failed").model_dump(),
        )
    return _candidate_to_v1(store, rec, preview=5)


@router.get("/v1/candidates_export", response_model=ExportResponseV1)
def export_candidates_v1(
    store: Annotated[CandidateStore, Depends(get_candidates)],
    only: Literal["all", "labeled"] = "all",
):
    rows: list[ExportRowV1] = []
    root = (DATA_DIR / "collected_people").resolve()
    for r in store.list_candidates(include_merged=True):
        st = str(r.status or "").strip().lower() or "unlabeled"
        if only == "labeled" and st != "labeled":
            continue
        folder = (root / r.candidate_id).resolve()
        if root not in folder.parents and folder != root:
            continue
        rows.append(
            ExportRowV1(
                candidate_id=r.candidate_id,
                first_name=r.first_name,
                last_name=r.last_name,
                job_title=r.job_title,
                status=st,
                samples_count=len(store.list_samples(r.candidate_id)),
                folder_path=str(folder),
            )
        )
    return ExportResponseV1(rows=rows)


def _csv_cell(v: str | None) -> str:
    s = "" if v is None else str(v)
    s = s.replace('"', '""')
    return f"\"{s}\""


@router.get("/v1/candidates_export.csv")
def export_candidates_csv_v1(
    store: Annotated[CandidateStore, Depends(get_candidates)],
    only: Literal["all", "labeled"] = "all",
):
    root = (DATA_DIR / "collected_people").resolve()
    lines = ["candidate_id,first_name,last_name,job_title,status,samples_count,folder_path"]
    for r in store.list_candidates(include_merged=True):
        st = str(r.status or "").strip().lower() or "unlabeled"
        if only == "labeled" and st != "labeled":
            continue
        folder = (root / r.candidate_id).resolve()
        if root not in folder.parents and folder != root:
            continue
        sc = len(store.list_samples(r.candidate_id))
        lines.append(
            ",".join(
                [
                    _csv_cell(r.candidate_id),
                    _csv_cell(r.first_name),
                    _csv_cell(r.last_name),
                    _csv_cell(r.job_title),
                    _csv_cell(st),
                    str(int(sc)),
                    _csv_cell(str(folder)),
                ]
            )
        )
    return PlainTextResponse("\n".join(lines), media_type="text/csv; charset=utf-8")


@router.get("/v1/demo/info", response_model=DemoInfoV1)
def demo_info_v1(store: Annotated[CandidateStore, Depends(get_candidates)]):
    root = (DATA_DIR / "collected_people").resolve()
    all_recs = store.list_candidates(include_merged=True)
    total = len(all_recs)
    labeled = sum(1 for r in all_recs if str(r.status) == "labeled")
    unlabeled = sum(1 for r in all_recs if str(r.status) == "unlabeled")
    rejected = sum(1 for r in all_recs if str(r.status) == "rejected")
    merged = sum(1 for r in all_recs if str(r.status) == "merged")
    return DemoInfoV1(
        storage_root=str(root),
        candidates_total=int(total),
        candidates_labeled=int(labeled),
        candidates_unlabeled=int(unlabeled),
        candidates_rejected=int(rejected),
        candidates_merged=int(merged),
    )


@router.post(
    "/v1/candidates/{candidate_id}/delete",
    responses={400: {"model": ErrorResponseV1}, 503: {"model": ErrorResponseV1}},
)
def delete_candidate_v1(
    store: Annotated[CandidateStore, Depends(get_candidates)],
    candidate_id: str,
):
    cid = str(candidate_id or "").strip()
    if not cid:
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(error="bad_request", detail="candidate_id is required").model_dump(),
        )
    deleted = bool(store.delete(cid))
    return {"candidate_id": cid, "deleted": deleted}
