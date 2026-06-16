"""/v1/unknowns endpoints: list clusters, profile, samples, assign, forget."""
from __future__ import annotations

from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import APIRouter, Depends, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse

from app.common import DATA_DIR, parse_tags
from app.identity import IdentityStore
from app.runtime import get_store, get_unknowns
from app.schemas import (
    AssignUnknownResponseV1,
    DeleteUnknownResponseV1,
    ErrorResponseV1,
    PersonV1,
    UnknownListResponseV1,
    UnknownProfileV1,
    UnknownSamplesResponseV1,
    UnknownSampleV1,
    UnknownV1,
)
from app.unknowns import UnknownStore

router = APIRouter()


@router.get("/v1/unknowns", response_model=UnknownListResponseV1)
def list_unknowns_v1(store: Annotated[UnknownStore, Depends(get_unknowns)]):
    unknowns = [
        UnknownV1(
            unknown_id=u.unknown_id,
            sample_count=int(u.embeddings.shape[0]),
            first_seen=u.first_seen,
            last_seen=u.last_seen,
            last_camera_id=u.last_camera_id,
            profile=(
                UnknownProfileV1(note=u.note, tags=list(u.tags), action=u.action)
                if (u.note or u.tags or u.action)
                else None
            ),
        )
        for u in store.list_unknowns()
    ]
    return UnknownListResponseV1(unknowns=unknowns)


@router.post(
    "/v1/unknowns/profile",
    response_model=UnknownV1,
    responses={400: {"model": ErrorResponseV1}, 503: {"model": ErrorResponseV1}},
)
def set_unknown_profile_v1(
    store: Annotated[UnknownStore, Depends(get_unknowns)],
    unknown_id: str = Form(..., description="Unknown cluster id, e.g. unk_xxx"),
    note: str = Form("", description="Optional note (free text)"),
    tags: str = Form("", description="Tags: comma-separated or JSON list"),
    action: str = Form("", description="Optional action hint, e.g. 'alert'"),
):
    uid = str(unknown_id or "").strip()
    if not uid:
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(error="bad_request", detail="unknown_id is required").model_dump(),
        )
    try:
        tag_list = parse_tags(tags)
    except ValueError as e:
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(error="bad_request", detail=str(e)).model_dump(),
        )
    rec = store.set_profile(uid, note=note, tags=tag_list, action=action)
    if rec is None:
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(error="bad_request", detail="unknown_id not found").model_dump(),
        )
    prof = UnknownProfileV1(note=rec.note, tags=list(rec.tags), action=rec.action) if (rec.note or rec.tags or rec.action) else None
    return UnknownV1(
        unknown_id=rec.unknown_id,
        sample_count=int(rec.embeddings.shape[0]),
        first_seen=rec.first_seen,
        last_seen=rec.last_seen,
        last_camera_id=rec.last_camera_id,
        profile=prof,
    )


@router.get("/v1/unknowns/{unknown_id}/samples", response_model=UnknownSamplesResponseV1)
def list_unknown_samples_v1(
    store: Annotated[UnknownStore, Depends(get_unknowns)],
    unknown_id: str,
):
    uid = str(unknown_id or "").strip()
    samples = store.list_samples(uid, limit=18)
    out = [
        UnknownSampleV1(
            sample_id=s.sample_id,
            unknown_id=s.unknown_id,
            timestamp=s.timestamp,
            camera_id=s.camera_id,
            url=f"/v1/unknowns/samples/{s.sample_id}",
        )
        for s in samples
    ]
    return UnknownSamplesResponseV1(unknown_id=uid, samples=out)


@router.get("/v1/unknowns/samples/{sample_id}")
def get_unknown_sample_v1(
    store: Annotated[UnknownStore, Depends(get_unknowns)],
    sample_id: str,
):
    s = store.get_sample(sample_id)
    if s is None:
        raise HTTPException(status_code=404, detail="sample not found")
    p = (DATA_DIR / Path(s.rel_path)).resolve()
    root = (DATA_DIR / "unknown_samples").resolve()
    if root not in p.parents:
        raise HTTPException(status_code=404, detail="sample not found")
    if not p.is_file():
        raise HTTPException(status_code=404, detail="sample file missing")
    return FileResponse(p, media_type="image/jpeg")


@router.post(
    "/v1/unknowns/assign",
    response_model=AssignUnknownResponseV1,
    responses={400: {"model": ErrorResponseV1}, 503: {"model": ErrorResponseV1}},
)
def assign_unknown_v1(
    store: Annotated[IdentityStore, Depends(get_store)],
    unknowns: Annotated[UnknownStore, Depends(get_unknowns)],
    unknown_id: str = Form(..., description="Unknown cluster id, e.g. unk_xxx"),
    person_id: str = Form("", description="Existing person_id to merge into"),
    label: str = Form("", description="If person_id empty, create a new person with this label"),
):
    uid = str(unknown_id or "").strip()
    if not uid:
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(error="bad_request", detail="unknown_id is required").model_dump(),
        )
    rec = unknowns.pop(uid)
    if rec is None:
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(error="bad_request", detail="unknown_id not found").model_dump(),
        )
    pid = str(person_id or "").strip() or None
    lbl = str(label or "").strip() or None
    if pid is None and lbl is None:
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(error="bad_request", detail="person_id or label is required").model_dump(),
        )
    embeddings = [e.astype(np.float32) for e in rec.embeddings]
    person = store.enroll_many(embeddings, person_id=pid, label=lbl)
    out = PersonV1(person_id=person.person_id, label=person.label, sample_count=int(person.embeddings.shape[0]))
    return AssignUnknownResponseV1(unknown_id=uid, person=out)


@router.post(
    "/v1/unknowns/forget",
    response_model=DeleteUnknownResponseV1,
    responses={400: {"model": ErrorResponseV1}, 503: {"model": ErrorResponseV1}},
)
def forget_unknown_v1(
    store: Annotated[UnknownStore, Depends(get_unknowns)],
    unknown_id: str = Form(..., description="Unknown cluster id, e.g. unk_xxx"),
):
    uid = str(unknown_id or "").strip()
    if not uid:
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(error="bad_request", detail="unknown_id is required").model_dump(),
        )
    deleted = bool(store.delete(uid))
    return DeleteUnknownResponseV1(unknown_id=uid, deleted=deleted)
