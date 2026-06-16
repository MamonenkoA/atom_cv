"""Shared mutable runtime state touched by both background threads and HTTP
handlers (collect pipeline, live overlay, track managers).

Kept in a single module so one instance is shared across importers. Mutate via
module attributes (``state.ipcam_live_overlay = ...``); the dicts are mutated in
place and the overlay is guarded by ``ipcam_overlay_lock``.
"""
from __future__ import annotations

import threading

import numpy as np

from app.observe import TrackManager

# Per-(camera, source, zone) tracker instances.
track_managers: dict[str, TrackManager] = {}

# IP-camera collect-pipeline bookkeeping (keyed by "camera|source").
collect_track_to_candidate: dict[str, dict[int, str]] = {}
collect_session_stats: dict[str, dict] = {}
collect_recent_thumb: dict[str, np.ndarray] = {}

# Latest live-overlay frame (a LiveOverlayFrameV1.model_dump()) and its guard.
ipcam_overlay_lock = threading.Lock()
ipcam_live_overlay: dict | None = None


def get_track_manager(camera_id: str, source_id: str | None, zone_id: str | None) -> TrackManager:
    key = f"{camera_id}|{source_id or ''}|{zone_id or ''}"
    mgr = track_managers.get(key)
    if mgr is None:
        mgr = TrackManager()
        track_managers[key] = mgr
    return mgr
