from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np


@dataclass(frozen=True)
class UnknownRecord:
    unknown_id: str
    embeddings: np.ndarray
    first_seen: str
    last_seen: str
    last_camera_id: str | None
    note: str | None = None
    tags: tuple[str, ...] = ()
    action: str | None = None


@dataclass(frozen=True)
class UnknownSample:
    sample_id: str
    unknown_id: str
    timestamp: str
    camera_id: str | None
    rel_path: str


class UnknownStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.sample_root = db_path.parent / "unknown_samples"
        self._lock = threading.Lock()
        self._records: dict[str, UnknownRecord] = {}
        self._samples_by_unknown: dict[str, list[UnknownSample]] = {}
        self._samples_by_id: dict[str, UnknownSample] = {}
        self._last_sample_ms: dict[str, int] = {}
        self._load()

    def list_unknowns(self) -> list[UnknownRecord]:
        with self._lock:
            return sorted(self._records.values(), key=lambda r: r.last_seen, reverse=True)

    def get(self, unknown_id: str) -> UnknownRecord | None:
        uid = str(unknown_id or "").strip()
        if not uid:
            return None
        with self._lock:
            return self._records.get(uid)

    def delete(self, unknown_id: str) -> bool:
        uid = str(unknown_id or "").strip()
        if not uid:
            return False
        with self._lock:
            existed = uid in self._records
            if existed:
                self._records.pop(uid, None)
                for s in self._samples_by_unknown.pop(uid, []):
                    self._samples_by_id.pop(s.sample_id, None)
                    (self.db_path.parent / s.rel_path).unlink(missing_ok=True)
                self._save()
            return existed

    def set_profile(
        self,
        unknown_id: str,
        *,
        note: str | None = None,
        tags: list[str] | None = None,
        action: str | None = None,
    ) -> UnknownRecord | None:
        uid = str(unknown_id or "").strip()
        if not uid:
            return None
        n = str(note).strip() if note is not None else None
        if n == "":
            n = None
        a = str(action).strip() if action is not None else None
        if a == "":
            a = None
        t: tuple[str, ...] = ()
        if tags is not None:
            cleaned = []
            for x in tags:
                s = str(x or "").strip()
                if not s:
                    continue
                cleaned.append(s)
            seen: set[str] = set()
            uniq: list[str] = []
            for x in cleaned:
                if x in seen:
                    continue
                seen.add(x)
                uniq.append(x)
            t = tuple(uniq)
        with self._lock:
            existing = self._records.get(uid)
            if existing is None:
                return None
            out = UnknownRecord(
                unknown_id=existing.unknown_id,
                embeddings=existing.embeddings,
                first_seen=existing.first_seen,
                last_seen=existing.last_seen,
                last_camera_id=existing.last_camera_id,
                note=n,
                tags=t if tags is not None else existing.tags,
                action=a,
            )
            self._records[uid] = out
            self._save()
            return out

    def match(
        self,
        embedding: np.ndarray,
        min_similarity: float,
        *,
        mode: str = "best",
    ) -> tuple[UnknownRecord | None, float | None]:
        with self._lock:
            records = list(self._records.values())
        if not records:
            return None, None

        emb = embedding.astype(np.float32)
        emb = emb / (float(np.linalg.norm(emb) + 1e-8))

        mode = str(mode or "best").strip().lower()
        if mode not in {"best", "mean"}:
            raise ValueError("mode must be 'best' or 'mean'")

        best_idx = -1
        best_sim = -1.0
        for i, r in enumerate(records):
            mat = r.embeddings.astype(np.float32)
            mat = mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-8)
            sims = mat @ emb
            sim = float(np.max(sims)) if mode == "best" else float(np.mean(sims))
            if sim > best_sim:
                best_sim = sim
                best_idx = i

        sim = float(best_sim)
        if sim < float(min_similarity):
            return None, sim
        return records[best_idx], sim

    def upsert_sample(
        self,
        unknown_id: str,
        embedding: np.ndarray,
        *,
        timestamp: str,
        camera_id: str | None,
    ) -> UnknownRecord:
        uid = str(unknown_id or "").strip()
        if not uid:
            raise ValueError("unknown_id is required")
        emb = embedding.astype(np.float32).reshape(1, -1)
        ts = str(timestamp or "").strip()
        if not ts:
            raise ValueError("timestamp is required")
        cam = str(camera_id or "").strip() or None
        with self._lock:
            existing = self._records.get(uid)
            if existing is None:
                rec = UnknownRecord(
                    unknown_id=uid,
                    embeddings=emb,
                    first_seen=ts,
                    last_seen=ts,
                    last_camera_id=cam,
                    note=None,
                    tags=(),
                    action=None,
                )
                self._records[uid] = rec
                self._save()
                return rec

            merged = np.concatenate([existing.embeddings, emb], axis=0).astype(np.float32)
            out = UnknownRecord(
                unknown_id=existing.unknown_id,
                embeddings=merged,
                first_seen=existing.first_seen,
                last_seen=ts,
                last_camera_id=cam or existing.last_camera_id,
                note=existing.note,
                tags=existing.tags,
                action=existing.action,
            )
            self._records[uid] = out
            self._save()
            return out

    def list_samples(self, unknown_id: str, *, limit: int = 12) -> list[UnknownSample]:
        uid = str(unknown_id or "").strip()
        if not uid:
            return []
        with self._lock:
            out = list(self._samples_by_unknown.get(uid, []))
        out.sort(key=lambda s: s.timestamp, reverse=True)
        return out[: int(limit)]

    def get_sample(self, sample_id: str) -> UnknownSample | None:
        sid = str(sample_id or "").strip()
        if not sid:
            return None
        with self._lock:
            return self._samples_by_id.get(sid)

    def add_sample_image(
        self,
        unknown_id: str,
        image_bgr: np.ndarray,
        *,
        timestamp: str,
        camera_id: str | None,
        max_samples: int = 6,
        min_interval_ms: int = 1500,
        now_ms: int | None = None,
        jpeg_quality: int = 88,
    ) -> UnknownSample | None:
        uid = str(unknown_id or "").strip()
        if not uid:
            return None
        if image_bgr is None or getattr(image_bgr, "size", 0) == 0:
            return None
        ts = str(timestamp or "").strip()
        if not ts:
            return None
        cam = str(camera_id or "").strip() or None
        now = int(now_ms) if now_ms is not None else 0

        with self._lock:
            last = int(self._last_sample_ms.get(uid, 0))
            if now > 0 and int(min_interval_ms) > 0 and now - last < int(min_interval_ms):
                return None

            sid = f"usmp_{uuid4().hex}"
            rel_dir = Path("unknown_samples") / uid
            rel_path = str((rel_dir / f"{sid}.jpg").as_posix())
            abs_dir = self.db_path.parent / rel_dir
            abs_dir.mkdir(parents=True, exist_ok=True)
            abs_path = self.db_path.parent / rel_path

            ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
            if not ok:
                return None
            abs_path.write_bytes(bytes(buf))

            sample = UnknownSample(sample_id=sid, unknown_id=uid, timestamp=ts, camera_id=cam, rel_path=rel_path)
            self._samples_by_id[sid] = sample
            self._samples_by_unknown.setdefault(uid, []).append(sample)
            self._last_sample_ms[uid] = now

            samples = self._samples_by_unknown.get(uid, [])
            samples.sort(key=lambda s: s.timestamp)
            while len(samples) > int(max_samples):
                victim = samples.pop(0)
                self._samples_by_id.pop(victim.sample_id, None)
                (self.db_path.parent / victim.rel_path).unlink(missing_ok=True)
            self._samples_by_unknown[uid] = samples

            self._save()
            return sample

    def match_or_create(
        self,
        embedding: np.ndarray,
        min_similarity: float,
        *,
        timestamp: str,
        camera_id: str | None,
        mode: str = "best",
    ) -> tuple[UnknownRecord, float | None, bool]:
        rec, sim = self.match(embedding, min_similarity=min_similarity, mode=mode)
        if rec is not None:
            updated = self.upsert_sample(rec.unknown_id, embedding, timestamp=timestamp, camera_id=camera_id)
            return updated, sim, False
        new_id = f"unk_{uuid4().hex}"
        created = self.upsert_sample(new_id, embedding, timestamp=timestamp, camera_id=camera_id)
        return created, sim, True

    def pop(self, unknown_id: str) -> UnknownRecord | None:
        uid = str(unknown_id or "").strip()
        if not uid:
            return None
        with self._lock:
            rec = self._records.pop(uid, None)
            if rec is not None:
                for s in self._samples_by_unknown.pop(uid, []):
                    self._samples_by_id.pop(s.sample_id, None)
                    (self.db_path.parent / s.rel_path).unlink(missing_ok=True)
                self._save()
            return rec

    def _load(self) -> None:
        if not self.db_path.is_file():
            return
        data = np.load(self.db_path, allow_pickle=False)
        keys = set(data.files)
        if {"unknown_ids", "first_seen", "last_seen", "last_camera_ids", "embedding_owner_ids", "embeddings"} <= keys:
            unknown_ids = [str(x) for x in data["unknown_ids"].tolist()]
            first_seen = [str(x) for x in data["first_seen"].tolist()]
            last_seen = [str(x) for x in data["last_seen"].tolist()]
            last_camera_ids = [str(x) for x in data["last_camera_ids"].tolist()]
            notes: list[str] | None = None
            actions: list[str] | None = None
            tags_json: list[str] | None = None
            if {"profile_notes", "profile_actions", "profile_tags_json"} <= keys:
                notes = [str(x) for x in data["profile_notes"].tolist()]
                actions = [str(x) for x in data["profile_actions"].tolist()]
                tags_json = [str(x) for x in data["profile_tags_json"].tolist()]
            owner_ids = [str(x) for x in data["embedding_owner_ids"].tolist()]
            embeddings = data["embeddings"].astype(np.float32)
            by_id: dict[str, list[np.ndarray]] = {uid: [] for uid in unknown_ids}
            for i, uid in enumerate(owner_ids):
                if uid in by_id and i < len(embeddings):
                    by_id[uid].append(embeddings[i].astype(np.float32))
            for i, uid in enumerate(unknown_ids):
                embs = by_id.get(uid) or []
                if not embs:
                    continue
                mat = np.stack(embs, axis=0).astype(np.float32)
                fs = first_seen[i] if i < len(first_seen) else ""
                ls = last_seen[i] if i < len(last_seen) else ""
                cam = last_camera_ids[i] if i < len(last_camera_ids) else ""
                cam = cam.strip() or None
                note = None
                if notes is not None and i < len(notes):
                    v = str(notes[i] or "").strip()
                    note = v or None
                action = None
                if actions is not None and i < len(actions):
                    v = str(actions[i] or "").strip()
                    action = v or None
                tag_tuple: tuple[str, ...] = ()
                if tags_json is not None and i < len(tags_json):
                    raw = str(tags_json[i] or "").strip()
                    if raw:
                        try:
                            parsed = json.loads(raw)
                        except Exception:
                            parsed = None
                        if isinstance(parsed, list):
                            cleaned: list[str] = []
                            for x in parsed:
                                s = str(x or "").strip()
                                if s:
                                    cleaned.append(s)
                            seen: set[str] = set()
                            uniq: list[str] = []
                            for x in cleaned:
                                if x in seen:
                                    continue
                                seen.add(x)
                                uniq.append(x)
                            tag_tuple = tuple(uniq)
                rec = UnknownRecord(
                    unknown_id=uid,
                    embeddings=mat,
                    first_seen=fs,
                    last_seen=ls,
                    last_camera_id=cam,
                    note=note,
                    tags=tag_tuple,
                    action=action,
                )
                self._records[uid] = rec

            if {"sample_ids", "sample_owner_ids", "sample_timestamps", "sample_camera_ids", "sample_relpaths"} <= keys:
                sample_ids = [str(x) for x in data["sample_ids"].tolist()]
                sample_owner_ids = [str(x) for x in data["sample_owner_ids"].tolist()]
                sample_timestamps = [str(x) for x in data["sample_timestamps"].tolist()]
                sample_camera_ids = [str(x) for x in data["sample_camera_ids"].tolist()]
                sample_relpaths = [str(x) for x in data["sample_relpaths"].tolist()]
                for i, sid in enumerate(sample_ids):
                    uid = sample_owner_ids[i] if i < len(sample_owner_ids) else ""
                    ts = sample_timestamps[i] if i < len(sample_timestamps) else ""
                    cam = sample_camera_ids[i] if i < len(sample_camera_ids) else ""
                    rp = sample_relpaths[i] if i < len(sample_relpaths) else ""
                    uid = str(uid).strip()
                    if not uid or not sid or not rp:
                        continue
                    cam = str(cam).strip() or None
                    s = UnknownSample(sample_id=sid, unknown_id=uid, timestamp=str(ts), camera_id=cam, rel_path=str(rp))
                    self._samples_by_id[sid] = s
                    self._samples_by_unknown.setdefault(uid, []).append(s)
            return

        raise ValueError("Unknown db format")

    def _save(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        unknown_ids: list[str] = []
        first_seen: list[str] = []
        last_seen: list[str] = []
        last_camera_ids: list[str] = []
        notes: list[str] = []
        actions: list[str] = []
        tags_json: list[str] = []
        owner_ids: list[str] = []
        embeddings: list[np.ndarray] = []
        for rec in self._records.values():
            unknown_ids.append(rec.unknown_id)
            first_seen.append(rec.first_seen)
            last_seen.append(rec.last_seen)
            last_camera_ids.append(rec.last_camera_id or "")
            notes.append(rec.note or "")
            actions.append(rec.action or "")
            tags_json.append(json.dumps(list(rec.tags), ensure_ascii=False))
            for emb in rec.embeddings:
                owner_ids.append(rec.unknown_id)
                embeddings.append(np.asarray(emb, dtype=np.float32))

        sample_ids: list[str] = []
        sample_owner_ids: list[str] = []
        sample_timestamps: list[str] = []
        sample_camera_ids: list[str] = []
        sample_relpaths: list[str] = []
        for uid, samples in self._samples_by_unknown.items():
            for s in samples:
                sample_ids.append(s.sample_id)
                sample_owner_ids.append(uid)
                sample_timestamps.append(s.timestamp)
                sample_camera_ids.append(s.camera_id or "")
                sample_relpaths.append(s.rel_path)
        if not unknown_ids or not embeddings:
            if self.db_path.exists():
                self.db_path.unlink(missing_ok=True)
            return
        np.savez(
            self.db_path,
            unknown_ids=np.array(unknown_ids, dtype=np.str_),
            first_seen=np.array(first_seen, dtype=np.str_),
            last_seen=np.array(last_seen, dtype=np.str_),
            last_camera_ids=np.array(last_camera_ids, dtype=np.str_),
            profile_notes=np.array(notes, dtype=np.str_),
            profile_actions=np.array(actions, dtype=np.str_),
            profile_tags_json=np.array(tags_json, dtype=np.str_),
            embedding_owner_ids=np.array(owner_ids, dtype=np.str_),
            embeddings=np.stack(embeddings, axis=0).astype(np.float32),
            sample_ids=np.array(sample_ids, dtype=np.str_),
            sample_owner_ids=np.array(sample_owner_ids, dtype=np.str_),
            sample_timestamps=np.array(sample_timestamps, dtype=np.str_),
            sample_camera_ids=np.array(sample_camera_ids, dtype=np.str_),
            sample_relpaths=np.array(sample_relpaths, dtype=np.str_),
        )
