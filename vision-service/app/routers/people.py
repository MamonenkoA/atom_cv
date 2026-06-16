"""/v1/people endpoints: list and multi-photo enroll."""
from __future__ import annotations

import os
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, UploadFile
from fastapi.responses import JSONResponse

from app.cv_utils import _yolo_boxes_to_items
from app.engine import VisionEngine, decode_image_upload
from app.identity import Embedder, IdentityStore, crop_largest_person
from app.runtime import get_embedder, get_engine, get_store
from app.schemas import EnrollResponseV1, ErrorResponseV1, PeopleListResponseV1, PersonV1

router = APIRouter()


@router.get("/v1/people", response_model=PeopleListResponseV1)
def list_people_v1(store: Annotated[IdentityStore, Depends(get_store)]):
    people = [
        PersonV1(person_id=p.person_id, label=p.label, sample_count=int(p.embeddings.shape[0]))
        for p in store.list_people()
    ]
    return PeopleListResponseV1(people=people)



@router.post(
    "/v1/people/enroll",
    response_model=EnrollResponseV1,
    responses={
        400: {"model": ErrorResponseV1},
        413: {"model": ErrorResponseV1},
        503: {"model": ErrorResponseV1},
    },
)
async def enroll_person_v1(
    engine: Annotated[VisionEngine, Depends(get_engine)],
    store: Annotated[IdentityStore, Depends(get_store)],
    embedder: Annotated[Embedder, Depends(get_embedder)],
    file: UploadFile = File(None, description="Single image with a person"),
    files: list[UploadFile] = File(None, description="Multiple images with a person"),
    label: str = Form("", description="Person label, e.g. 'Ivan'"),
    person_id: str = Form("", description="Existing person_id to add samples to"),
):
    max_mb = int(os.environ.get("MAX_UPLOAD_MB", "200"))
    uploads: list[UploadFile] = []
    if files:
        uploads.extend(files)
    if file is not None:
        uploads.append(file)
    if not uploads:
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(error="bad_request", detail="file or files is required").model_dump(),
        )

    try:
        target_label = str(label or "").strip() or None
        target_person_id = str(person_id or "").strip() or None
        embeddings: list = []
        for up in uploads:
            raw = await up.read()
            if len(raw) > max_mb * 1024 * 1024:
                return JSONResponse(
                    status_code=413,
                    content=ErrorResponseV1(
                        error="payload_too_large",
                        detail=f"Max {max_mb} MB per file",
                    ).model_dump(),
                )
            img = decode_image_upload(raw)
            h, w = img.shape[:2]
            res = engine.model.predict(img, classes=[0], verbose=False)[0]
            items = _yolo_boxes_to_items(res, frame_index=0, width=w, height=h)
            crop = crop_largest_person(img, [x.model_dump() for x in items])
            if crop is None:
                crop = img
            embeddings.append(embedder.embed_bgr(crop))
        rec = store.enroll_many(embeddings, label=target_label, person_id=target_person_id)
        return EnrollResponseV1(
            person=PersonV1(
                person_id=rec.person_id,
                label=rec.label,
                sample_count=int(rec.embeddings.shape[0]),
            ),
            embedding_dim=int(rec.embeddings.shape[1]),
            sample_count=int(rec.embeddings.shape[0]),
        )
    except ValueError as e:
        return JSONResponse(
            status_code=400,
            content=ErrorResponseV1(error="bad_request", detail=str(e)).model_dump(),
        )
    except Exception as e:
        return JSONResponse(
            status_code=503,
            content=ErrorResponseV1(error="enroll_failed", detail=str(e)).model_dump(),
        )
