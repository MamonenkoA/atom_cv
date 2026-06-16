"""Shared runtime singletons and their FastAPI dependency providers.

The heavy objects (YOLO engine, embedder, on-disk stores) are constructed once
during the app lifespan and assigned onto this module. Route modules depend on
the ``get_*`` providers below instead of reaching into ``main`` directly, which
keeps the routers importable without pulling in the whole app.

Access pattern: read/assign as module attributes (``runtime.engine = ...``) so a
single instance is shared across every importer.
"""
from __future__ import annotations

from fastapi import HTTPException

from app.candidates import CandidateStore
from app.engine import VisionEngine
from app.identity import Embedder, IdentityStore
from app.observe import PresenceManager
from app.unknowns import UnknownStore

# Set by app.main lifespan; None until startup completes.
engine: VisionEngine | None = None
store: IdentityStore | None = None
embedder: Embedder | None = None
unknowns: UnknownStore | None = None
presence_manager: PresenceManager | None = None
candidates: CandidateStore | None = None


def get_engine() -> VisionEngine:
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine not ready")
    return engine


def get_store() -> IdentityStore:
    if store is None:
        raise HTTPException(status_code=503, detail="Identity store not ready")
    return store


def get_embedder() -> Embedder:
    if embedder is None:
        raise HTTPException(status_code=503, detail="Embedder not ready")
    return embedder


def get_unknowns() -> UnknownStore:
    if unknowns is None:
        raise HTTPException(status_code=503, detail="Unknown store not ready")
    return unknowns


def get_presence_manager() -> PresenceManager:
    if presence_manager is None:
        raise HTTPException(status_code=503, detail="Presence manager not ready")
    return presence_manager


def get_candidates() -> CandidateStore:
    if candidates is None:
        raise HTTPException(status_code=503, detail="Candidate store not ready")
    return candidates
