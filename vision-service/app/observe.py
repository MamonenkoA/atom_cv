from __future__ import annotations

from dataclasses import dataclass
import threading
from time import time
from uuid import uuid4


def now_ms() -> int:
    return int(time() * 1000.0)


def iou_norm(a: dict, b: dict) -> float:
    ax1, ay1, ax2, ay2 = float(a["x1"]), float(a["y1"]), float(a["x2"]), float(a["y2"])
    bx1, by1, bx2, by2 = float(b["x1"]), float(b["y1"]), float(b["x2"]), float(b["y2"])
    x1 = max(ax1, bx1)
    y1 = max(ay1, by1)
    x2 = min(ax2, bx2)
    y2 = min(ay2, by2)
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    if ua <= 1e-8:
        return 0.0
    return inter / ua


@dataclass
class Track:
    track_id: int
    bbox_norm: dict
    last_seen_ms: int
    last_emit_ms: int
    last_identity_key: str


class TrackManager:
    def __init__(self, *, iou_threshold: float = 0.25, ttl_ms: int = 9000) -> None:
        self.iou_threshold = float(iou_threshold)
        self.ttl_ms = int(ttl_ms)
        self._next_track_id = 1
        self._tracks: dict[int, Track] = {}

    def gc(self, now: int) -> None:
        dead = [tid for tid, t in self._tracks.items() if now - t.last_seen_ms > self.ttl_ms]
        for tid in dead:
            self._tracks.pop(tid, None)

    def assign_tracks(self, detections: list[dict], now: int) -> None:
        self.gc(now)
        unused_tracks = set(self._tracks.keys())
        for det in detections:
            best_tid = None
            best_iou = self.iou_threshold
            bb = det.get("bbox_norm") or {}
            for tid in list(unused_tracks):
                t = self._tracks.get(tid)
                if t is None:
                    unused_tracks.discard(tid)
                    continue
                v = iou_norm(bb, t.bbox_norm)
                if v > best_iou:
                    best_iou = v
                    best_tid = tid
            if best_tid is None:
                tid = self._next_track_id
                self._next_track_id += 1
                det["track_id"] = tid
                self._tracks[tid] = Track(
                    track_id=tid,
                    bbox_norm=bb,
                    last_seen_ms=now,
                    last_emit_ms=0,
                    last_identity_key="",
                )
            else:
                det["track_id"] = best_tid
                unused_tracks.discard(best_tid)
                t = self._tracks[best_tid]
                t.bbox_norm = bb
                t.last_seen_ms = now

    def upsert_track(self, track_id: int, bbox_norm: dict, now: int) -> None:
        self.gc(now)
        tid = int(track_id)
        bb = bbox_norm or {}
        t = self._tracks.get(tid)
        if t is None:
            self._tracks[tid] = Track(
                track_id=tid,
                bbox_norm=bb,
                last_seen_ms=now,
                last_emit_ms=0,
                last_identity_key="",
            )
            return
        t.bbox_norm = bb
        t.last_seen_ms = now

    def should_emit(
        self,
        track_id: int,
        identity_key: str,
        now: int,
        emit_interval_ms: int,
    ) -> bool:
        t = self._tracks.get(track_id)
        if t is None:
            return True
        if t.last_emit_ms <= 0:
            return True
        if identity_key and identity_key != t.last_identity_key:
            return True
        return now - t.last_emit_ms >= int(emit_interval_ms)

    def mark_emitted(self, track_id: int, identity_key: str, now: int) -> None:
        t = self._tracks.get(track_id)
        if t is None:
            return
        t.last_emit_ms = now
        t.last_identity_key = identity_key


def new_observation_id() -> str:
    return f"obs_{uuid4().hex}"


@dataclass
class PresenceSession:
    session_id: str
    identity_key: str
    camera_id: str
    zone_id: str | None
    source_id: str | None
    started_ms: int
    last_seen_ms: int
    last_heartbeat_ms: int
    started_at: str
    last_seen_at: str
    person: dict


class PresenceManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[tuple[str, str, str | None, str | None], PresenceSession] = {}
        self._by_identity: dict[str, set[tuple[str, str, str | None, str | None]]] = {}

    def on_seen(
        self,
        *,
        identity_key: str,
        person: dict,
        timestamp: str,
        camera_id: str,
        zone_id: str | None,
        source_id: str | None,
        now: int,
        heartbeat_interval_ms: int,
    ) -> list[dict]:
        key = (str(identity_key), str(camera_id), zone_id, source_id)
        ts = str(timestamp)
        events: list[dict] = []
        with self._lock:
            existing = self._sessions.get(key)

            others = set(self._by_identity.get(str(identity_key), set()))
            for k in list(others):
                if k == key:
                    continue
                s = self._sessions.pop(k, None)
                if s is None:
                    continue
                self._by_identity.get(str(identity_key), set()).discard(k)
                events.append(
                    {
                        "event_type": "present_ended",
                        "session_id": s.session_id,
                        "timestamp": ts,
                        "camera_id": s.camera_id,
                        "zone_id": s.zone_id,
                        "source_id": s.source_id,
                        "identity_key": s.identity_key,
                        "person": s.person,
                        "started_at": s.started_at,
                        "last_seen_at": s.last_seen_at,
                        "ended_at": ts,
                        "duration_ms": int(max(0, s.last_seen_ms - s.started_ms)),
                        "reason": "moved",
                    }
                )

            if existing is None:
                sid = f"psess_{uuid4().hex}"
                sess = PresenceSession(
                    session_id=sid,
                    identity_key=str(identity_key),
                    camera_id=str(camera_id),
                    zone_id=zone_id,
                    source_id=source_id,
                    started_ms=int(now),
                    last_seen_ms=int(now),
                    last_heartbeat_ms=int(now),
                    started_at=ts,
                    last_seen_at=ts,
                    person=dict(person or {}),
                )
                self._sessions[key] = sess
                self._by_identity.setdefault(str(identity_key), set()).add(key)
                events.append(
                    {
                        "event_type": "present_started",
                        "session_id": sid,
                        "timestamp": ts,
                        "camera_id": str(camera_id),
                        "zone_id": zone_id,
                        "source_id": source_id,
                        "identity_key": str(identity_key),
                        "person": dict(person or {}),
                        "started_at": ts,
                        "last_seen_at": ts,
                        "ended_at": None,
                        "duration_ms": None,
                        "reason": None,
                    }
                )
                return events

            existing.last_seen_ms = int(now)
            existing.last_seen_at = ts
            existing.person = dict(person or existing.person or {})
            hb = int(heartbeat_interval_ms)
            if hb > 0:
                if existing.last_heartbeat_ms < 0 or int(now) - int(existing.last_heartbeat_ms) >= hb:
                    existing.last_heartbeat_ms = int(now)
                    events.append(
                        {
                            "event_type": "present_heartbeat",
                            "session_id": existing.session_id,
                            "timestamp": ts,
                            "camera_id": existing.camera_id,
                            "zone_id": existing.zone_id,
                            "source_id": existing.source_id,
                            "identity_key": existing.identity_key,
                            "person": dict(existing.person or {}),
                            "started_at": existing.started_at,
                            "last_seen_at": ts,
                            "ended_at": None,
                            "duration_ms": int(max(0, existing.last_seen_ms - existing.started_ms)),
                            "reason": None,
                        }
                    )
            return events

    def sweep(self, *, timestamp: str, now: int, end_timeout_ms: int) -> list[dict]:
        ttl = int(end_timeout_ms)
        if ttl <= 0:
            return []
        ts = str(timestamp)
        events: list[dict] = []
        with self._lock:
            dead = [k for k, s in self._sessions.items() if int(now) - int(s.last_seen_ms) >= ttl]
            for k in dead:
                s = self._sessions.pop(k, None)
                if s is None:
                    continue
                self._by_identity.get(s.identity_key, set()).discard(k)
                events.append(
                    {
                        "event_type": "present_ended",
                        "session_id": s.session_id,
                        "timestamp": ts,
                        "camera_id": s.camera_id,
                        "zone_id": s.zone_id,
                        "source_id": s.source_id,
                        "identity_key": s.identity_key,
                        "person": dict(s.person or {}),
                        "started_at": s.started_at,
                        "last_seen_at": s.last_seen_at,
                        "ended_at": ts,
                        "duration_ms": int(max(0, s.last_seen_ms - s.started_ms)),
                        "reason": "timeout",
                    }
                )
        return events
