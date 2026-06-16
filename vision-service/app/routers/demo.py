"""Demo HTML pages plus health and favicon endpoints."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, RedirectResponse

from app.common import STATIC_DIR

router = APIRouter()


@router.get("/health")
def health():
    return {"status": "ok", "service": "vision-cv"}


@router.get("/favicon.ico")
def favicon():
    path = STATIC_DIR / "assets" / "atomai-favicon.svg"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="favicon missing")
    return FileResponse(path, media_type="image/svg+xml")


@router.get("/demo/webcam")
def webcam_demo_redirect():
    """Старый URL: ведём на раздел «Камеры»."""
    return RedirectResponse("/demo/cameras", status_code=307)


@router.get("/demo/cameras")
def demo_cameras_page():
    path = STATIC_DIR / "demo_cameras.html"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="cameras demo missing")
    return FileResponse(path, media_type="text/html; charset=utf-8")


@router.get("/demo/employees")
def demo_employees_page():
    path = STATIC_DIR / "demo_employees.html"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="employees demo missing")
    return FileResponse(path, media_type="text/html; charset=utf-8")


@router.get("/demo/unknowns")
def demo_unknowns_page():
    path = STATIC_DIR / "demo_unknowns.html"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="unknowns demo missing")
    return FileResponse(path, media_type="text/html; charset=utf-8")


@router.get("/demo/live")
def live_monitor_demo_page():
    path = STATIC_DIR / "demo_live.html"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="live demo missing")
    return FileResponse(path, media_type="text/html; charset=utf-8")


@router.get("/demo")
def demo_index_page():
    path = STATIC_DIR / "demo_index.html"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="demo index missing")
    return FileResponse(path, media_type="text/html; charset=utf-8")


@router.get("/demo/people")
def people_demo_page():
    path = STATIC_DIR / "demo_people.html"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="people demo missing")
    return FileResponse(path, media_type="text/html; charset=utf-8")


@router.get("/demo/identify")
def identify_demo_page():
    path = STATIC_DIR / "demo_identify.html"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="identify demo missing")
    return FileResponse(path, media_type="text/html; charset=utf-8")
