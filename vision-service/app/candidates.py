from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np


def _upscale_for_archive(image_bgr: np.ndarray) -> np.ndarray:
    """Увеличивает очень мелкие кропы перед сохранением (субпоток RTSP → меньше «лесенки» в превью)."""
    if image_bgr is None or getattr(image_bgr, "size", 0) == 0:
        return image_bgr
    min_side = int(os.environ.get("CANDIDATE_SAMPLE_MIN_SHORT_PX", "240") or 240)
    max_long = int(os.environ.get("CANDIDATE_SAMPLE_MAX_LONG_PX", "1280") or 1280)
    if min_side <= 0:
        return image_bgr
    h, w = image_bgr.shape[:2]
    if min(h, w) >= min_side:
        return image_bgr
    scale = float(min_side) / float(max(1, min(h, w)))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    long_side = max(nw, nh)
    if max_long > 0 and long_side > max_long:
        s2 = max_long / float(long_side)
        nw = max(1, int(round(nw * s2)))
        nh = max(1, int(round(nh * s2)))
    return cv2.resize(image_bgr, (nw, nh), interpolation=cv2.INTER_LANCZOS4)


@dataclass(frozen=True)
class CandidateRecord:
    candidate_id: str
    embeddings: np.ndarray
    created_at: str
    updated_at: str
    source_camera_id: str | None
    status: str
    person_id: str | None = None
    first_name: str | None = None
    last_name: str | None = None
    job_title: str | None = None
    best_face_score: float | None = None
    best_match_score: float | None = None
    last_match_score: float | None = None
    last_seen_at: str | None = None
    merged_into: str | None = None


@dataclass(frozen=True)
class CandidateSample:
    sample_id: str
    candidate_id: str
    timestamp: str
    camera_id: str | None
    person_rel_path: str
    face_rel_path: str | None
    score: float
    face_score: float | None
    sharpness: float | None


class CandidateStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.root = db_path.parent / "collected_people"
        self._lock = threading.Lock()
        self._records: dict[str, CandidateRecord] = {}
        self._samples_by_candidate: dict[str, list[CandidateSample]] = {}
        self._samples_by_id: dict[str, CandidateSample] = {}
        self._last_saved_ms: dict[str, int] = {}
        self._load()

    def list_candidates(self, *, include_merged: bool = False) -> list[CandidateRecord]:
        with self._lock:
            recs = list(self._records.values())
        if not include_merged:
            recs = [r for r in recs if str(r.status) != "merged"]
        return sorted(recs, key=lambda r: r.updated_at, reverse=True)

    def get(self, candidate_id: str) -> CandidateRecord | None:
        cid = str(candidate_id or "").strip()
        if not cid:
            return None
        with self._lock:
            return self._records.get(cid)

    def list_samples(self, candidate_id: str, *, limit: int | None = None) -> list[CandidateSample]:
        cid = str(candidate_id or "").strip()
        if not cid:
            return []
        with self._lock:
            out = list(self._samples_by_candidate.get(cid, []))
        out.sort(key=lambda s: (float(s.score), s.timestamp), reverse=True)
        if limit is None:
            return out
        return out[: int(limit)]

    def get_sample(self, sample_id: str) -> CandidateSample | None:
        sid = str(sample_id or "").strip()
        if not sid:
            return None
        with self._lock:
            return self._samples_by_id.get(sid)

    def match(
        self,
        embedding: np.ndarray,
        min_similarity: float,
        *,
        mode: str = "best",
        include_merged: bool = False,
    ) -> tuple[CandidateRecord | None, float | None]:
        with self._lock:
            records = list(self._records.values())
        if not include_merged:
            records = [r for r in records if str(r.status) not in {"merged", "rejected"}]
        if not records:
            return None, None

        emb = np.asarray(embedding, dtype=np.float32)
        emb = emb / (float(np.linalg.norm(emb) + 1e-8))

        mode = str(mode or "best").strip().lower()
        if mode not in {"best", "mean"}:
            raise ValueError("mode must be 'best' or 'mean'")

        best_idx = -1
        best_sim = -1.0
        for i, r in enumerate(records):
            mat = np.asarray(r.embeddings, dtype=np.float32)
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

    @staticmethod
    def max_cross_similarity(emb_a: np.ndarray, emb_b: np.ndarray) -> float:
        mat_a = np.asarray(emb_a, dtype=np.float32)
        mat_b = np.asarray(emb_b, dtype=np.float32)
        if mat_a.size == 0 or mat_b.size == 0:
            return 0.0
        if mat_a.ndim == 1:
            mat_a = mat_a.reshape(1, -1)
        if mat_b.ndim == 1:
            mat_b = mat_b.reshape(1, -1)
        mat_a = mat_a / (np.linalg.norm(mat_a, axis=1, keepdims=True) + 1e-8)
        mat_b = mat_b / (np.linalg.norm(mat_b, axis=1, keepdims=True) + 1e-8)
        return float(np.max(mat_a @ mat_b.T))

    def find_similar_to(
        self,
        candidate_id: str,
        *,
        min_similarity: float = 0.86,
        limit: int = 8,
        include_merged: bool = False,
        status_filter: str | None = None,
    ) -> list[tuple[CandidateRecord, float]]:
        cid = str(candidate_id or "").strip()
        if not cid:
            return []
        with self._lock:
            src = self._records.get(cid)
            if src is None or src.embeddings.size == 0:
                return []
            records = list(self._records.values())
        if not include_merged:
            records = [r for r in records if str(r.status) not in {"merged", "rejected"}]
        if status_filter:
            sf = str(status_filter).strip().lower()
            records = [r for r in records if str(r.status) == sf]
        out: list[tuple[CandidateRecord, float]] = []
        for r in records:
            if r.candidate_id == cid or r.embeddings.size == 0:
                continue
            sim = self.max_cross_similarity(src.embeddings, r.embeddings)
            if sim >= float(min_similarity):
                out.append((r, sim))
        out.sort(key=lambda x: x[1], reverse=True)
        return out[: max(1, int(limit))]

    def list_similar_pairs(
        self,
        *,
        min_similarity: float = 0.86,
        status_filter: str | None = "unlabeled",
        max_candidates: int = 80,
        max_pairs: int = 40,
        include_merged: bool = False,
    ) -> list[tuple[str, str, float]]:
        with self._lock:
            records = list(self._records.values())
        if not include_merged:
            records = [r for r in records if str(r.status) not in {"merged", "rejected"}]
        if status_filter:
            sf = str(status_filter).strip().lower()
            records = [r for r in records if str(r.status) == sf]
        records = [r for r in records if r.embeddings.size > 0]
        records.sort(key=lambda r: r.updated_at, reverse=True)
        records = records[: max(2, int(max_candidates))]
        pairs: list[tuple[str, str, float]] = []
        for i in range(len(records)):
            for j in range(i + 1, len(records)):
                a, b = records[i], records[j]
                sim = self.max_cross_similarity(a.embeddings, b.embeddings)
                if sim >= float(min_similarity):
                    pairs.append((a.candidate_id, b.candidate_id, sim))
        pairs.sort(key=lambda x: x[2], reverse=True)
        return pairs[: max(0, int(max_pairs))]

    def match_or_create(
        self,
        embedding: np.ndarray,
        min_similarity: float,
        *,
        timestamp: str,
        camera_id: str | None,
        mode: str = "best",
    ) -> tuple[CandidateRecord, float | None, bool]:
        rec, sim = self.match(embedding, min_similarity=min_similarity, mode=mode)
        if rec is not None:
            updated = self._upsert_embedding(
                rec.candidate_id,
                embedding,
                timestamp=timestamp,
                camera_id=camera_id,
                match_score=sim,
            )
            return updated, sim, False
        new_id = f"cand_{uuid4().hex}"
        created = self._upsert_embedding(
            new_id,
            embedding,
            timestamp=timestamp,
            camera_id=camera_id,
            match_score=sim,
        )
        return created, sim, True

    def add_embedding(
        self,
        candidate_id: str,
        embedding: np.ndarray,
        *,
        timestamp: str,
        camera_id: str | None,
        match_score: float | None,
    ) -> CandidateRecord | None:
        cid = str(candidate_id or "").strip()
        if not cid:
            return None
        with self._lock:
            if cid not in self._records:
                return None
        return self._upsert_embedding(cid, embedding, timestamp=timestamp, camera_id=camera_id, match_score=match_score)

    def set_label(
        self,
        candidate_id: str,
        *,
        first_name: str | None,
        last_name: str | None,
        job_title: str | None,
        updated_at: str,
    ) -> CandidateRecord | None:
        cid = str(candidate_id or "").strip()
        if not cid:
            return None
        fn = str(first_name).strip() if first_name is not None else None
        ln = str(last_name).strip() if last_name is not None else None
        jt = str(job_title).strip() if job_title is not None else None
        if fn == "":
            fn = None
        if ln == "":
            ln = None
        if jt == "":
            jt = None
        with self._lock:
            existing = self._records.get(cid)
            if existing is None:
                return None
            out = CandidateRecord(
                candidate_id=existing.candidate_id,
                embeddings=existing.embeddings,
                created_at=existing.created_at,
                updated_at=str(updated_at),
                source_camera_id=existing.source_camera_id,
                status="labeled",
                person_id=existing.person_id,
                first_name=fn,
                last_name=ln,
                job_title=jt,
                best_face_score=existing.best_face_score,
                best_match_score=existing.best_match_score,
                last_match_score=existing.last_match_score,
                last_seen_at=existing.last_seen_at,
                merged_into=existing.merged_into,
            )
            self._records[cid] = out
            self._write_profile_locked(out)
            self._save_locked()
            return out

    def link_person_id(self, candidate_id: str, *, person_id: str, updated_at: str) -> CandidateRecord | None:
        cid = str(candidate_id or "").strip()
        pid = str(person_id or "").strip()
        ts = str(updated_at or "").strip()
        if not cid or not pid or not ts:
            return None
        with self._lock:
            existing = self._records.get(cid)
            if existing is None:
                return None
            out = CandidateRecord(
                candidate_id=existing.candidate_id,
                embeddings=existing.embeddings,
                created_at=existing.created_at,
                updated_at=ts,
                source_camera_id=existing.source_camera_id,
                status=existing.status,
                person_id=pid,
                first_name=existing.first_name,
                last_name=existing.last_name,
                job_title=existing.job_title,
                best_face_score=existing.best_face_score,
                best_match_score=existing.best_match_score,
                last_match_score=existing.last_match_score,
                last_seen_at=existing.last_seen_at,
                merged_into=existing.merged_into,
            )
            self._records[cid] = out
            self._write_profile_locked(out)
            self._save_locked()
            return out

    def set_status(self, candidate_id: str, *, status: str, updated_at: str) -> CandidateRecord | None:
        cid = str(candidate_id or "").strip()
        st = str(status or "").strip().lower()
        if not cid or st not in {"unlabeled", "labeled", "merged", "rejected"}:
            return None
        with self._lock:
            existing = self._records.get(cid)
            if existing is None:
                return None
            out = CandidateRecord(
                candidate_id=existing.candidate_id,
                embeddings=existing.embeddings,
                created_at=existing.created_at,
                updated_at=str(updated_at),
                source_camera_id=existing.source_camera_id,
                status=st,
                person_id=existing.person_id,
                first_name=existing.first_name,
                last_name=existing.last_name,
                job_title=existing.job_title,
                best_face_score=existing.best_face_score,
                best_match_score=existing.best_match_score,
                last_match_score=existing.last_match_score,
                last_seen_at=existing.last_seen_at,
                merged_into=existing.merged_into,
            )
            self._records[cid] = out
            self._write_profile_locked(out)
            self._save_locked()
            return out

    def delete(self, candidate_id: str) -> bool:
        cid = str(candidate_id or "").strip()
        if not cid:
            return False
        with self._lock:
            existed = cid in self._records
            if not existed:
                return False
            self._records.pop(cid, None)
            for s in self._samples_by_candidate.pop(cid, []):
                self._samples_by_id.pop(s.sample_id, None)
                (self.db_path.parent / s.person_rel_path).unlink(missing_ok=True)
                if s.face_rel_path:
                    (self.db_path.parent / s.face_rel_path).unlink(missing_ok=True)
            self._last_saved_ms.pop(cid, None)
            folder = self.root / cid
            if folder.is_dir():
                for p in sorted(folder.rglob("*"), key=lambda x: len(str(x)), reverse=True):
                    if p.is_file():
                        p.unlink(missing_ok=True)
                    elif p.is_dir():
                        p.rmdir()
                folder.rmdir()
            self._save_locked()
            return True

    def merge(self, *, src_candidate_id: str, dst_candidate_id: str, updated_at: str) -> CandidateRecord | None:
        src = str(src_candidate_id or "").strip()
        dst = str(dst_candidate_id or "").strip()
        if not src or not dst or src == dst:
            return None
        with self._lock:
            a = self._records.get(src)
            b = self._records.get(dst)
            if a is None or b is None:
                return None

            moved_samples = self._samples_by_candidate.get(src, [])
            for s in moved_samples:
                new_person_rel = self._move_sample_file_locked(s.person_rel_path, dst)
                new_face_rel = None
                if s.face_rel_path:
                    new_face_rel = self._move_sample_file_locked(s.face_rel_path, dst)
                moved = CandidateSample(
                    sample_id=s.sample_id,
                    candidate_id=dst,
                    timestamp=s.timestamp,
                    camera_id=s.camera_id,
                    person_rel_path=new_person_rel,
                    face_rel_path=new_face_rel,
                    score=float(s.score),
                    face_score=s.face_score,
                    sharpness=s.sharpness,
                )
                self._samples_by_id[s.sample_id] = moved
                self._samples_by_candidate.setdefault(dst, []).append(moved)

            self._samples_by_candidate[src] = []

            merged_emb = np.concatenate([b.embeddings, a.embeddings], axis=0).astype(np.float32)
            out_b = CandidateRecord(
                candidate_id=b.candidate_id,
                embeddings=merged_emb,
                created_at=b.created_at,
                updated_at=str(updated_at),
                source_camera_id=b.source_camera_id or a.source_camera_id,
                status=b.status,
                person_id=b.person_id,
                first_name=b.first_name,
                last_name=b.last_name,
                job_title=b.job_title,
                best_face_score=b.best_face_score,
                best_match_score=b.best_match_score,
                last_match_score=b.last_match_score,
                last_seen_at=b.last_seen_at,
                merged_into=b.merged_into,
            )
            self._records[dst] = out_b

            out_a = CandidateRecord(
                candidate_id=a.candidate_id,
                embeddings=a.embeddings,
                created_at=a.created_at,
                updated_at=str(updated_at),
                source_camera_id=a.source_camera_id,
                status="merged",
                person_id=a.person_id,
                first_name=a.first_name,
                last_name=a.last_name,
                job_title=a.job_title,
                best_face_score=a.best_face_score,
                best_match_score=a.best_match_score,
                last_match_score=a.last_match_score,
                last_seen_at=a.last_seen_at,
                merged_into=dst,
            )
            self._records[src] = out_a

            self._write_profile_locked(out_b)
            self._write_profile_locked(out_a)
            self._save_locked()
            return out_b

    def try_add_sample(
        self,
        candidate_id: str,
        *,
        timestamp: str,
        camera_id: str | None,
        now_ms: int,
        person_bgr: np.ndarray,
        face_bgr: np.ndarray | None,
        score: float,
        face_score: float | None,
        sharpness: float | None,
        max_samples: int = 30,
        min_interval_ms: int = 900,
        dedupe_similarity: float = 0.97,
        embedding: np.ndarray | None = None,
    ) -> CandidateSample | None:
        cid = str(candidate_id or "").strip()
        if not cid:
            return None
        if person_bgr is None or getattr(person_bgr, "size", 0) == 0:
            return None

        ts = str(timestamp or "").strip()
        if not ts:
            return None
        cam = str(camera_id or "").strip() or None

        with self._lock:
            rec = self._records.get(cid)
            if rec is None:
                return None

            last_ms = int(self._last_saved_ms.get(cid, 0))
            if int(min_interval_ms) > 0 and now_ms - last_ms < int(min_interval_ms):
                return None

            existing = list(self._samples_by_candidate.get(cid, []))
            # Первый снимок: эмбеддинг только что попал в rec — dedupe давал sim≈1 и блокировал все фото.
            if (
                embedding is not None
                and len(existing) > 0
                and rec.embeddings is not None
                and rec.embeddings.size > 0
            ):
                emb = np.asarray(embedding, dtype=np.float32)
                emb = emb / (float(np.linalg.norm(emb) + 1e-8))
                mat = np.asarray(rec.embeddings, dtype=np.float32)
                mat = mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-8)
                sims = mat @ emb
                if float(np.max(sims)) >= float(dedupe_similarity):
                    return None

            existing.sort(key=lambda s: float(s.score))
            if len(existing) >= int(max_samples):
                worst = existing[0]
                if float(score) <= float(worst.score) + 0.05:
                    return None
                self._remove_sample_locked(worst)
                existing = [s for s in existing if s.sample_id != worst.sample_id]

            sid = f"csmp_{uuid4().hex}"
            rel_dir = Path("collected_people") / cid / "samples"
            abs_dir = self.db_path.parent / rel_dir
            abs_dir.mkdir(parents=True, exist_ok=True)

            person_rel = str((rel_dir / f"{sid}_person.webp").as_posix())
            face_rel = str((rel_dir / f"{sid}_face.webp").as_posix()) if face_bgr is not None else None

            person_save = _upscale_for_archive(person_bgr)
            face_save = _upscale_for_archive(face_bgr) if face_bgr is not None else None

            if not self._write_webp_locked(self.db_path.parent / person_rel, person_save):
                return None
            if face_save is not None and face_rel is not None:
                self._write_webp_locked(self.db_path.parent / face_rel, face_save)

            sample = CandidateSample(
                sample_id=sid,
                candidate_id=cid,
                timestamp=ts,
                camera_id=cam,
                person_rel_path=person_rel,
                face_rel_path=face_rel,
                score=float(score),
                face_score=float(face_score) if face_score is not None else None,
                sharpness=float(sharpness) if sharpness is not None else None,
            )
            self._samples_by_id[sid] = sample
            self._samples_by_candidate.setdefault(cid, []).append(sample)
            self._last_saved_ms[cid] = int(now_ms)

            best_face = rec.best_face_score
            if face_score is not None:
                if best_face is None or float(face_score) > float(best_face):
                    best_face = float(face_score)

            updated = CandidateRecord(
                candidate_id=rec.candidate_id,
                embeddings=rec.embeddings,
                created_at=rec.created_at,
                updated_at=ts,
                source_camera_id=rec.source_camera_id or cam,
                status=rec.status,
                person_id=rec.person_id,
                first_name=rec.first_name,
                last_name=rec.last_name,
                job_title=rec.job_title,
                best_face_score=best_face,
                best_match_score=rec.best_match_score,
                last_match_score=rec.last_match_score,
                last_seen_at=ts,
                merged_into=rec.merged_into,
            )
            self._records[cid] = updated
            self._write_profile_locked(updated)
            self._save_locked()
            return sample

    def _upsert_embedding(
        self,
        candidate_id: str,
        embedding: np.ndarray,
        *,
        timestamp: str,
        camera_id: str | None,
        match_score: float | None,
    ) -> CandidateRecord:
        cid = str(candidate_id or "").strip()
        if not cid:
            raise ValueError("candidate_id is required")
        ts = str(timestamp or "").strip()
        if not ts:
            raise ValueError("timestamp is required")
        cam = str(camera_id or "").strip() or None
        emb = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
        with self._lock:
            existing = self._records.get(cid)
            if existing is None:
                out = CandidateRecord(
                    candidate_id=cid,
                    embeddings=emb,
                    created_at=ts,
                    updated_at=ts,
                    source_camera_id=cam,
                    status="unlabeled",
                    person_id=None,
                    first_name=None,
                    last_name=None,
                    job_title=None,
                    best_face_score=None,
                    best_match_score=(float(match_score) if match_score is not None else None),
                    last_match_score=(float(match_score) if match_score is not None else None),
                    last_seen_at=ts,
                    merged_into=None,
                )
                self._records[cid] = out
                self._write_profile_locked(out)
                self._save_locked()
                return out

            merged = np.concatenate([existing.embeddings, emb], axis=0).astype(np.float32)
            best_match = existing.best_match_score
            if match_score is not None:
                if best_match is None or float(match_score) > float(best_match):
                    best_match = float(match_score)
            out = CandidateRecord(
                candidate_id=existing.candidate_id,
                embeddings=merged,
                created_at=existing.created_at,
                updated_at=ts,
                source_camera_id=cam or existing.source_camera_id,
                status=existing.status,
                person_id=existing.person_id,
                first_name=existing.first_name,
                last_name=existing.last_name,
                job_title=existing.job_title,
                best_face_score=existing.best_face_score,
                best_match_score=best_match,
                last_match_score=(float(match_score) if match_score is not None else existing.last_match_score),
                last_seen_at=ts,
                merged_into=existing.merged_into,
            )
            self._records[cid] = out
            self._write_profile_locked(out)
            self._save_locked()
            return out

    def _remove_sample_locked(self, sample: CandidateSample) -> None:
        self._samples_by_id.pop(sample.sample_id, None)
        lst = self._samples_by_candidate.get(sample.candidate_id, [])
        self._samples_by_candidate[sample.candidate_id] = [s for s in lst if s.sample_id != sample.sample_id]
        (self.db_path.parent / sample.person_rel_path).unlink(missing_ok=True)
        if sample.face_rel_path:
            (self.db_path.parent / sample.face_rel_path).unlink(missing_ok=True)

    def _move_sample_file_locked(self, rel_path: str, dst_candidate_id: str) -> str:
        rp = str(rel_path or "").strip()
        if not rp:
            return rp
        src_path = self.db_path.parent / rp
        name = src_path.name
        dst_dir = Path("collected_people") / dst_candidate_id / "samples"
        abs_dst_dir = self.db_path.parent / dst_dir
        abs_dst_dir.mkdir(parents=True, exist_ok=True)
        dst_rel = str((dst_dir / name).as_posix())
        dst_path = self.db_path.parent / dst_rel
        if src_path.is_file():
            dst_path.write_bytes(src_path.read_bytes())
            src_path.unlink(missing_ok=True)
        return dst_rel

    def _write_profile_locked(self, rec: CandidateRecord) -> None:
        folder = self.root / rec.candidate_id
        folder.mkdir(parents=True, exist_ok=True)
        profile_path = folder / "profile.json"
        samples = list(self._samples_by_candidate.get(rec.candidate_id, []))
        samples_count = len(samples)
        face_samples_count = sum(1 for s in samples if s.face_rel_path)
        person_samples_count = samples_count
        payload = {
            "candidate_id": rec.candidate_id,
            "created_at": rec.created_at,
            "updated_at": rec.updated_at,
            "samples_count": int(samples_count),
            "face_samples_count": int(face_samples_count),
            "person_samples_count": int(person_samples_count),
            "best_face_score": rec.best_face_score,
            "best_match_score": rec.best_match_score,
            "last_match_score": rec.last_match_score,
            "last_seen_at": rec.last_seen_at,
            "source_camera_id": rec.source_camera_id,
            "status": rec.status,
            "person_id": rec.person_id,
            "first_name": rec.first_name,
            "last_name": rec.last_name,
            "job_title": rec.job_title,
            "merged_into": rec.merged_into,
        }
        profile_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def _write_webp_locked(self, path: Path, image_bgr: np.ndarray, *, quality: int | None = None) -> bool:
        if quality is None:
            quality = int(os.environ.get("CANDIDATE_WEBP_QUALITY", "93") or 93)
        quality = max(40, min(100, int(quality)))
        ok, buf = cv2.imencode(".webp", image_bgr, [int(cv2.IMWRITE_WEBP_QUALITY), int(quality)])
        if not ok:
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bytes(buf))
        return True

    def _load(self) -> None:
        if not self.db_path.is_file():
            return
        data = np.load(self.db_path, allow_pickle=False)
        keys = set(data.files)
        if {
            "candidate_ids",
            "created_at",
            "updated_at",
            "source_camera_ids",
            "status",
            "person_ids",
            "first_names",
            "last_names",
            "job_titles",
            "best_face_scores",
            "merged_into",
            "embedding_owner_ids",
            "embeddings",
            "sample_ids",
            "sample_owner_ids",
            "sample_timestamps",
            "sample_camera_ids",
            "sample_person_relpaths",
            "sample_face_relpaths",
            "sample_scores",
            "sample_face_scores",
            "sample_sharpness",
        } <= keys:
            candidate_ids = [str(x) for x in data["candidate_ids"].tolist()]
            created_at = [str(x) for x in data["created_at"].tolist()]
            updated_at = [str(x) for x in data["updated_at"].tolist()]
            source_camera_ids = [str(x) for x in data["source_camera_ids"].tolist()]
            status = [str(x) for x in data["status"].tolist()]
            person_ids = [str(x) for x in data["person_ids"].tolist()]
            first_names = [str(x) for x in data["first_names"].tolist()]
            last_names = [str(x) for x in data["last_names"].tolist()]
            job_titles = [str(x) for x in data["job_titles"].tolist()]
            best_face_scores = data["best_face_scores"].astype(np.float32).tolist()
            merged_into = [str(x) for x in data["merged_into"].tolist()]
            best_match_scores = data["best_match_scores"].astype(np.float32).tolist() if "best_match_scores" in keys else None
            last_match_scores = data["last_match_scores"].astype(np.float32).tolist() if "last_match_scores" in keys else None
            last_seen_at = [str(x) for x in data["last_seen_at"].tolist()] if "last_seen_at" in keys else None

            owner_ids = [str(x) for x in data["embedding_owner_ids"].tolist()]
            embeddings = data["embeddings"].astype(np.float32)
            by_id: dict[str, list[np.ndarray]] = {cid: [] for cid in candidate_ids}
            for i, cid in enumerate(owner_ids):
                if cid in by_id and i < len(embeddings):
                    by_id[cid].append(embeddings[i].astype(np.float32))
            for i, cid in enumerate(candidate_ids):
                embs = by_id.get(cid) or []
                if not embs:
                    continue
                mat = np.stack(embs, axis=0).astype(np.float32)
                cam = source_camera_ids[i] if i < len(source_camera_ids) else ""
                cam = cam.strip() or None
                st = status[i] if i < len(status) else "unlabeled"
                st = str(st or "unlabeled").strip().lower()
                if st == "reviewed":
                    st = "labeled"
                if st == "archived":
                    st = "rejected"
                pid = person_ids[i] if i < len(person_ids) else ""
                pid = pid.strip() or None
                fn = first_names[i] if i < len(first_names) else ""
                ln = last_names[i] if i < len(last_names) else ""
                jt = job_titles[i] if i < len(job_titles) else ""
                fn = fn.strip() or None
                ln = ln.strip() or None
                jt = jt.strip() or None
                bfs = best_face_scores[i] if i < len(best_face_scores) else None
                bfs_v = float(bfs) if bfs is not None and not np.isnan(bfs) else None
                bms_v = None
                if best_match_scores is not None and i < len(best_match_scores):
                    v = best_match_scores[i]
                    bms_v = float(v) if v is not None and not np.isnan(v) else None
                lms_v = None
                if last_match_scores is not None and i < len(last_match_scores):
                    v = last_match_scores[i]
                    lms_v = float(v) if v is not None and not np.isnan(v) else None
                lsa = None
                if last_seen_at is not None and i < len(last_seen_at):
                    v = str(last_seen_at[i] or "").strip()
                    lsa = v or None
                mi = merged_into[i] if i < len(merged_into) else ""
                mi = str(mi).strip() or None
                rec = CandidateRecord(
                    candidate_id=cid,
                    embeddings=mat,
                    created_at=created_at[i] if i < len(created_at) else "",
                    updated_at=updated_at[i] if i < len(updated_at) else "",
                    source_camera_id=cam,
                    status=str(st or "unlabeled"),
                    person_id=pid,
                    first_name=fn,
                    last_name=ln,
                    job_title=jt,
                    best_face_score=bfs_v,
                    best_match_score=bms_v,
                    last_match_score=lms_v,
                    last_seen_at=lsa,
                    merged_into=mi,
                )
                self._records[cid] = rec

            sample_ids = [str(x) for x in data["sample_ids"].tolist()]
            sample_owner_ids = [str(x) for x in data["sample_owner_ids"].tolist()]
            sample_timestamps = [str(x) for x in data["sample_timestamps"].tolist()]
            sample_camera_ids = [str(x) for x in data["sample_camera_ids"].tolist()]
            sample_person_relpaths = [str(x) for x in data["sample_person_relpaths"].tolist()]
            sample_face_relpaths = [str(x) for x in data["sample_face_relpaths"].tolist()]
            sample_scores = data["sample_scores"].astype(np.float32).tolist()
            sample_face_scores = data["sample_face_scores"].astype(np.float32).tolist()
            sample_sharpness = data["sample_sharpness"].astype(np.float32).tolist()
            for i, sid in enumerate(sample_ids):
                cid = sample_owner_ids[i] if i < len(sample_owner_ids) else ""
                ts = sample_timestamps[i] if i < len(sample_timestamps) else ""
                cam = sample_camera_ids[i] if i < len(sample_camera_ids) else ""
                prp = sample_person_relpaths[i] if i < len(sample_person_relpaths) else ""
                frp = sample_face_relpaths[i] if i < len(sample_face_relpaths) else ""
                if not sid or not cid or not prp:
                    continue
                cam = str(cam).strip() or None
                frp = str(frp).strip() or None
                fs = sample_face_scores[i] if i < len(sample_face_scores) else None
                sh = sample_sharpness[i] if i < len(sample_sharpness) else None
                fs_v = float(fs) if fs is not None and not np.isnan(fs) else None
                sh_v = float(sh) if sh is not None and not np.isnan(sh) else None
                s = CandidateSample(
                    sample_id=sid,
                    candidate_id=str(cid),
                    timestamp=str(ts),
                    camera_id=cam,
                    person_rel_path=str(prp),
                    face_rel_path=frp,
                    score=float(sample_scores[i]) if i < len(sample_scores) else 0.0,
                    face_score=fs_v,
                    sharpness=sh_v,
                )
                self._samples_by_id[sid] = s
                self._samples_by_candidate.setdefault(str(cid), []).append(s)
            return
        raise ValueError("Candidate db format")

    def _save_locked(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        candidate_ids: list[str] = []
        created_at: list[str] = []
        updated_at: list[str] = []
        source_camera_ids: list[str] = []
        status: list[str] = []
        person_ids: list[str] = []
        first_names: list[str] = []
        last_names: list[str] = []
        job_titles: list[str] = []
        best_face_scores: list[float] = []
        best_match_scores: list[float] = []
        last_match_scores: list[float] = []
        last_seen_at: list[str] = []
        merged_into: list[str] = []

        owner_ids: list[str] = []
        embeddings: list[np.ndarray] = []
        for rec in self._records.values():
            candidate_ids.append(rec.candidate_id)
            created_at.append(rec.created_at)
            updated_at.append(rec.updated_at)
            source_camera_ids.append(rec.source_camera_id or "")
            status.append(rec.status or "unlabeled")
            person_ids.append(rec.person_id or "")
            first_names.append(rec.first_name or "")
            last_names.append(rec.last_name or "")
            job_titles.append(rec.job_title or "")
            best_face_scores.append(float(rec.best_face_score) if rec.best_face_score is not None else float("nan"))
            best_match_scores.append(float(rec.best_match_score) if rec.best_match_score is not None else float("nan"))
            last_match_scores.append(float(rec.last_match_score) if rec.last_match_score is not None else float("nan"))
            last_seen_at.append(str(rec.last_seen_at or ""))
            merged_into.append(rec.merged_into or "")
            for emb in rec.embeddings:
                owner_ids.append(rec.candidate_id)
                embeddings.append(np.asarray(emb, dtype=np.float32))

        sample_ids: list[str] = []
        sample_owner_ids: list[str] = []
        sample_timestamps: list[str] = []
        sample_camera_ids: list[str] = []
        sample_person_relpaths: list[str] = []
        sample_face_relpaths: list[str] = []
        sample_scores: list[float] = []
        sample_face_scores: list[float] = []
        sample_sharpness: list[float] = []
        for cid, samples in self._samples_by_candidate.items():
            for s in samples:
                sample_ids.append(s.sample_id)
                sample_owner_ids.append(cid)
                sample_timestamps.append(s.timestamp)
                sample_camera_ids.append(s.camera_id or "")
                sample_person_relpaths.append(s.person_rel_path)
                sample_face_relpaths.append(s.face_rel_path or "")
                sample_scores.append(float(s.score))
                sample_face_scores.append(float(s.face_score) if s.face_score is not None else float("nan"))
                sample_sharpness.append(float(s.sharpness) if s.sharpness is not None else float("nan"))

        if not candidate_ids or not embeddings:
            if self.db_path.exists():
                self.db_path.unlink(missing_ok=True)
            return

        np.savez(
            self.db_path,
            candidate_ids=np.array(candidate_ids, dtype=np.str_),
            created_at=np.array(created_at, dtype=np.str_),
            updated_at=np.array(updated_at, dtype=np.str_),
            source_camera_ids=np.array(source_camera_ids, dtype=np.str_),
            status=np.array(status, dtype=np.str_),
            person_ids=np.array(person_ids, dtype=np.str_),
            first_names=np.array(first_names, dtype=np.str_),
            last_names=np.array(last_names, dtype=np.str_),
            job_titles=np.array(job_titles, dtype=np.str_),
            best_face_scores=np.array(best_face_scores, dtype=np.float32),
            best_match_scores=np.array(best_match_scores, dtype=np.float32),
            last_match_scores=np.array(last_match_scores, dtype=np.float32),
            last_seen_at=np.array(last_seen_at, dtype=np.str_),
            merged_into=np.array(merged_into, dtype=np.str_),
            embedding_owner_ids=np.array(owner_ids, dtype=np.str_),
            embeddings=np.stack(embeddings, axis=0).astype(np.float32),
            sample_ids=np.array(sample_ids, dtype=np.str_),
            sample_owner_ids=np.array(sample_owner_ids, dtype=np.str_),
            sample_timestamps=np.array(sample_timestamps, dtype=np.str_),
            sample_camera_ids=np.array(sample_camera_ids, dtype=np.str_),
            sample_person_relpaths=np.array(sample_person_relpaths, dtype=np.str_),
            sample_face_relpaths=np.array(sample_face_relpaths, dtype=np.str_),
            sample_scores=np.array(sample_scores, dtype=np.float32),
            sample_face_scores=np.array(sample_face_scores, dtype=np.float32),
            sample_sharpness=np.array(sample_sharpness, dtype=np.float32),
        )
