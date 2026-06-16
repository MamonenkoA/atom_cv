from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import Compose


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@dataclass(frozen=True)
class PersonRecord:
    person_id: str
    label: str
    embeddings: np.ndarray


class Embedder:
    def __init__(self) -> None:
        self.device = _device()
        weights = ResNet18_Weights.DEFAULT
        backbone = resnet18(weights=weights)
        self.model = torch.nn.Sequential(*list(backbone.children())[:-1]).to(self.device).eval()
        self.preprocess: Compose = weights.transforms()

    @torch.no_grad()
    def embed_bgr(self, image_bgr: np.ndarray) -> np.ndarray:
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Empty image")
        if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError("Expected BGR image with 3 channels")

        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        x = self.preprocess(pil).unsqueeze(0).to(self.device)
        feat = self.model(x).flatten(1)
        feat = torch.nn.functional.normalize(feat, p=2.0, dim=1)
        return feat.squeeze(0).detach().cpu().numpy().astype(np.float32)


class IdentityStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        self._records: dict[str, PersonRecord] = {}
        self._label_to_id: dict[str, str] = {}
        self._load()

    def list_people(self) -> list[PersonRecord]:
        with self._lock:
            return list(self._records.values())

    def get(self, person_id: str) -> PersonRecord | None:
        person_id = str(person_id or "").strip()
        if not person_id:
            return None
        with self._lock:
            return self._records.get(person_id)

    def get_by_label(self, label: str) -> PersonRecord | None:
        key = str(label or "").strip().lower()
        if not key:
            return None
        with self._lock:
            pid = self._label_to_id.get(key)
            return self._records.get(pid) if pid else None

    def enroll(
        self,
        embedding: np.ndarray,
        *,
        label: str | None = None,
        person_id: str | None = None,
    ) -> PersonRecord:
        if embedding is None or embedding.size == 0:
            raise ValueError("embedding is required")

        pid = str(person_id or "").strip()
        lbl = str(label or "").strip()
        if not pid and not lbl:
            raise ValueError("label or person_id is required")

        emb = embedding.astype(np.float32).reshape(1, -1)

        with self._lock:
            existing: PersonRecord | None = None
            if pid:
                existing = self._records.get(pid)
            if existing is None and lbl:
                existing = self._records.get(self._label_to_id.get(lbl.lower(), ""))

            if existing is None:
                if not lbl:
                    raise ValueError("label is required when creating a new person")
                new_id = str(uuid4())
                rec = PersonRecord(person_id=new_id, label=lbl, embeddings=emb)
                self._records[new_id] = rec
                self._label_to_id[lbl.lower()] = new_id
                self._save()
                return rec

            merged = np.concatenate([existing.embeddings, emb], axis=0).astype(np.float32)
            out = PersonRecord(person_id=existing.person_id, label=existing.label, embeddings=merged)
            self._records[existing.person_id] = out
            self._label_to_id[existing.label.lower()] = existing.person_id
            self._save()
            return out

    def enroll_many(
        self,
        embeddings: list[np.ndarray],
        *,
        label: str | None = None,
        person_id: str | None = None,
    ) -> PersonRecord:
        if not embeddings:
            raise ValueError("at least one embedding is required")
        rec: PersonRecord | None = None
        for emb in embeddings:
            rec = self.enroll(emb, label=label, person_id=person_id)
            person_id = rec.person_id
            label = rec.label
        if rec is None:
            raise ValueError("enroll_many failed")
        return rec

    def delete(self, person_id: str) -> bool:
        with self._lock:
            existed = person_id in self._records
            if existed:
                rec = self._records.pop(person_id, None)
                if rec is not None:
                    self._label_to_id.pop(rec.label.lower(), None)
                self._save()
            return existed

    def match(
        self,
        embedding: np.ndarray,
        min_similarity: float,
        *,
        mode: str = "best",
    ) -> tuple[PersonRecord | None, float | None]:
        with self._lock:
            records = list(self._records.values())
        if not records:
            return None, None

        emb = embedding.astype(np.float32)
        denom = float(np.linalg.norm(emb) + 1e-8)
        emb = emb / denom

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

    def _load(self) -> None:
        if not self.db_path.is_file():
            return
        data = np.load(self.db_path, allow_pickle=False)
        keys = set(data.files)
        if {"people_ids", "people_labels", "embedding_owner_ids", "embeddings"} <= keys:
            people_ids = [str(x) for x in data["people_ids"].tolist()]
            people_labels = [str(x) for x in data["people_labels"].tolist()]
            owner_ids = [str(x) for x in data["embedding_owner_ids"].tolist()]
            embeddings = data["embeddings"].astype(np.float32)
            by_id: dict[str, list[np.ndarray]] = {pid: [] for pid in people_ids}
            for i, pid in enumerate(owner_ids):
                if pid in by_id and i < len(embeddings):
                    by_id[pid].append(embeddings[i].astype(np.float32))
            for i, pid in enumerate(people_ids):
                lbl = people_labels[i] if i < len(people_labels) else pid
                embs = by_id.get(pid) or []
                if not embs:
                    continue
                mat = np.stack(embs, axis=0).astype(np.float32)
                rec = PersonRecord(person_id=pid, label=lbl, embeddings=mat)
                self._records[pid] = rec
                self._label_to_id[lbl.lower()] = pid
            return

        if {"ids", "labels", "embeddings"} <= keys:
            ids = [str(x) for x in data["ids"].tolist()]
            labels = [str(x) for x in data["labels"].tolist()]
            embeddings = data["embeddings"].astype(np.float32)
            for i, person_id in enumerate(ids):
                lbl = labels[i] if i < len(labels) else person_id
                emb = embeddings[i].astype(np.float32).reshape(1, -1)
                rec = PersonRecord(person_id=person_id, label=lbl, embeddings=emb)
                self._records[person_id] = rec
                self._label_to_id[lbl.lower()] = person_id
            return

        raise ValueError("Unknown db format")

    def _save(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        people_ids: list[str] = []
        people_labels: list[str] = []
        owner_ids: list[str] = []
        embeddings: list[np.ndarray] = []
        for rec in self._records.values():
            people_ids.append(rec.person_id)
            people_labels.append(rec.label)
            for emb in rec.embeddings:
                owner_ids.append(rec.person_id)
                embeddings.append(np.asarray(emb, dtype=np.float32))
        if not people_ids or not embeddings:
            if self.db_path.exists():
                self.db_path.unlink(missing_ok=True)
            return
        np.savez(
            self.db_path,
            people_ids=np.array(people_ids, dtype=np.str_),
            people_labels=np.array(people_labels, dtype=np.str_),
            embedding_owner_ids=np.array(owner_ids, dtype=np.str_),
            embeddings=np.stack(embeddings, axis=0).astype(np.float32),
        )


def expand_bbox_norm(bbox_norm: dict, *, margin: float = 0.08) -> dict:
    """Расширить нормализованный bbox на долю ширины/высоты (кадр по краям)."""
    if not bbox_norm:
        return bbox_norm
    try:
        x1 = float(bbox_norm["x1"])
        y1 = float(bbox_norm["y1"])
        x2 = float(bbox_norm["x2"])
        y2 = float(bbox_norm["y2"])
    except (KeyError, TypeError, ValueError):
        return bbox_norm
    if x2 <= x1 or y2 <= y1:
        return bbox_norm
    m = float(max(0.0, margin))
    w = x2 - x1
    h = y2 - y1
    dx = w * m * 0.5
    dy = h * m * 0.5
    nx1 = max(0.0, x1 - dx)
    ny1 = max(0.0, y1 - dy)
    nx2 = min(1.0, x2 + dx)
    ny2 = min(1.0, y2 + dy)
    if nx2 <= nx1 or ny2 <= ny1:
        return bbox_norm
    return {"x1": nx1, "y1": ny1, "x2": nx2, "y2": ny2}


def crop_from_bbox_norm(image_bgr: np.ndarray, bbox_norm: dict) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    x1 = int(max(0, min(w - 1, round(float(bbox_norm["x1"]) * w))))
    y1 = int(max(0, min(h - 1, round(float(bbox_norm["y1"]) * h))))
    x2 = int(max(1, min(w, round(float(bbox_norm["x2"]) * w))))
    y2 = int(max(1, min(h, round(float(bbox_norm["y2"]) * h))))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Invalid bbox")
    return image_bgr[y1:y2, x1:x2].copy()


def crop_largest_person(image_bgr: np.ndarray, detections: list[dict]) -> np.ndarray | None:
    best = None
    best_area = 0.0
    for d in detections:
        if int(d.get("class_id", -1)) != 0:
            continue
        b = d.get("bbox_norm") or {}
        area = float(max(0.0, (b.get("x2", 0) - b.get("x1", 0))) * max(0.0, (b.get("y2", 0) - b.get("y1", 0))))
        if area > best_area:
            best_area = area
            best = b
    if best is None:
        return None
    return crop_from_bbox_norm(image_bgr, best)
