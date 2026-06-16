"""HTTP JSON contract v1 — stable field names for main project integration."""

from typing import Literal

from pydantic import BaseModel, Field


class BBoxNorm(BaseModel):
    """Bounding box in normalized image coordinates (origin top-left)."""

    x1: float = Field(..., description="Left, 0..1")
    y1: float = Field(..., description="Top, 0..1")
    x2: float = Field(..., description="Right, 0..1")
    y2: float = Field(..., description="Bottom, 0..1")


class DetectionItem(BaseModel):
    frame_index: int = Field(..., ge=0)
    track_id: int | None = Field(
        None,
        description="Stable id when task=track and tracker assigns ids",
    )
    class_id: int
    class_name: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox_norm: BBoxNorm


class MediaInfo(BaseModel):
    kind: Literal["image", "video"]
    width: int = Field(..., ge=1)
    height: int = Field(..., ge=1)
    frame_count: int = Field(..., ge=1)


class InferenceResponseV1(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    task: Literal["detect", "track"]
    model_name: str
    media: MediaInfo
    detections: list[DetectionItem]


class ErrorResponseV1(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    error: str
    detail: str | None = None


class LineNorm(BaseModel):
    x1: float = Field(..., ge=0.0, le=1.0)
    y1: float = Field(..., ge=0.0, le=1.0)
    x2: float = Field(..., ge=0.0, le=1.0)
    y2: float = Field(..., ge=0.0, le=1.0)


class CounterSummary(BaseModel):
    total_in: int = Field(..., ge=0)
    total_out: int = Field(..., ge=0)
    net: int
    unique_tracks_seen: int = Field(..., ge=0)


class CountEvent(BaseModel):
    frame_index: int = Field(..., ge=0)
    track_id: int = Field(..., ge=0)
    direction: Literal["in", "out"]
    class_id: int
    class_name: str


class CountResponseV1(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    task: Literal["count"]
    model_name: str
    media: MediaInfo
    line_norm: LineNorm
    class_filter: list[int] = Field(default_factory=list)
    summary: CounterSummary
    events: list[CountEvent]


class PersonV1(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    person_id: str
    label: str
    sample_count: int | None = Field(None, ge=0)


class PeopleListResponseV1(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    people: list[PersonV1]


class EnrollResponseV1(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    person: PersonV1
    embedding_dim: int
    sample_count: int | None = Field(None, ge=0)


class UnknownProfileV1(BaseModel):
    note: str | None = None
    tags: list[str] = Field(default_factory=list)
    action: str | None = None



class UnknownV1(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    unknown_id: str
    sample_count: int = Field(..., ge=0)
    first_seen: str
    last_seen: str
    profile: UnknownProfileV1 | None = None


class UnknownListResponseV1(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    unknowns: list[UnknownV1]


class AssignUnknownResponseV1(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    unknown_id: str
    person: PersonV1


class DeleteUnknownResponseV1(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    unknown_id: str
    deleted: bool


class UnknownSampleV1(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    sample_id: str
    unknown_id: str
    timestamp: str
    camera_id: str | None = None
    url: str


class UnknownSamplesResponseV1(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    unknown_id: str
    samples: list[UnknownSampleV1]


class IdentifyItemV1(BaseModel):
    frame_index: int = Field(..., ge=0)
    track_id: int | None = Field(None, ge=0)
    class_id: int
    class_name: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox_norm: BBoxNorm
    matched: bool
    is_known: bool | None = None
    person_id: str | None = None
    label: str | None = None
    similarity: float | None = None
    match_score: float | None = None
    threshold_used: float | None = None
    bbox: list[int] | None = Field(None, description="Pixel xyxy: [x1,y1,x2,y2]")
    face_bbox: list[int] | None = Field(None, description="Pixel xyxy for face if available")
    job_id: str | None = None
    camera_id: str | None = None
    zone_id: str | None = None
    source_id: str | None = None
    timestamp: str | None = None
    meta: dict | None = None
    person: "ObservationPersonV1 | None" = None


class IdentifyResponseV1(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    task: Literal["identify"] = "identify"
    model_name: str
    media: MediaInfo
    min_similarity: float
    items: list[IdentifyItemV1]
    observations: list["ObservationV1"] | None = None
    presence_events: list["PresenceEventV1"] | None = None


class ObservationPersonV1(BaseModel):
    person_id: str | None = None
    unknown_id: str | None = Field(
        None,
        description="Stable id for unknown person cluster (when is_known=false)",
    )
    label: str
    is_known: bool
    match_score: float | None = None
    threshold_used: float
    profile: UnknownProfileV1 | None = None


class PresenceEventV1(BaseModel):
    event_id: str
    timestamp: str
    job_id: str | None = None
    camera_id: str
    zone_id: str | None = None
    source_id: str | None = None
    session_id: str
    person: ObservationPersonV1
    event_type: Literal["present_started", "present_heartbeat", "present_ended"]
    started_at: str
    last_seen_at: str
    ended_at: str | None = None
    duration_ms: int | None = Field(None, ge=0)
    reason: str | None = None


class ObservationV1(BaseModel):
    observation_id: str
    timestamp: str
    job_id: str | None = None
    camera_id: str
    zone_id: str | None = None
    source_id: str | None = None
    track_id: int | None = None
    frame_index: int | None = None
    person: ObservationPersonV1
    bbox: list[int] | None = None
    face_bbox: list[int] | None = None
    event_type: Literal["seen"] = "seen"
    meta: dict | None = None


class ObserveResponseV1(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    task: Literal["observe"] = "observe"
    observations: list[ObservationV1]
    presence_events: list[PresenceEventV1] | None = None


class CandidateLabelV1(BaseModel):
    first_name: str | None = None
    last_name: str | None = None
    job_title: str | None = None


class CandidateV1(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    candidate_id: str
    status: Literal["unlabeled", "labeled", "merged", "rejected"]
    created_at: str
    updated_at: str
    samples_count: int = Field(..., ge=0)
    face_samples_count: int = Field(0, ge=0)
    person_samples_count: int = Field(0, ge=0)
    best_face_score: float | None = None
    best_match_score: float | None = None
    last_match_score: float | None = None
    last_seen_at: str | None = None
    source_camera_id: str | None = None
    person_id: str | None = Field(None, description="People DB person_id после promote")
    label: CandidateLabelV1 | None = None
    merged_into: str | None = None
    preview_urls: list[str] = Field(default_factory=list)


class CandidateSampleV1(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    sample_id: str
    candidate_id: str
    timestamp: str
    camera_id: str | None = None
    person_url: str
    face_url: str | None = None
    score: float
    face_score: float | None = None
    sharpness: float | None = None


class CandidateListResponseV1(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    candidates: list[CandidateV1]


class CandidateDetailResponseV1(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    candidate: CandidateV1
    best_samples: list[CandidateSampleV1] = Field(default_factory=list)
    samples: list[CandidateSampleV1]


class SimilarCandidateItemV1(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    candidate_id: str
    similarity: float = Field(..., ge=0.0, le=1.0)
    status: str
    samples_count: int = Field(..., ge=0)
    preview_url: str | None = None


class CandidateSimilarResponseV1(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    candidate_id: str
    min_similarity: float
    similar: list[SimilarCandidateItemV1] = Field(default_factory=list)


class SimilarPairV1(BaseModel):
    candidate_id_a: str
    candidate_id_b: str
    similarity: float = Field(..., ge=0.0, le=1.0)


class CandidateSimilarPairsResponseV1(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    min_similarity: float
    pairs: list[SimilarPairV1] = Field(default_factory=list)


class CandidatePromoteResponseV1(BaseModel):
    """Кандидат перенесён в базу людей (IdentityStore)."""

    schema_version: Literal["1.0"] = "1.0"
    person: PersonV1
    candidate: CandidateV1


class CollectDetectionV1(BaseModel):
    bbox: list[int]
    face_bbox: list[int] | None = None
    candidate_id: str
    similarity: float | None = None
    saved_sample_id: str | None = None


class CollectStatsV1(BaseModel):
    saved: int = Field(0, ge=0)
    rejected_quality: int = Field(0, ge=0)
    rejected_duplicate: int = Field(0, ge=0)
    new_candidates_session: int = Field(0, ge=0)
    recent_candidates: list[str] = Field(default_factory=list)


class CollectFrameResponseV1(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    task: Literal["collect"] = "collect"
    detections: list[CollectDetectionV1]
    saved_samples: list[CandidateSampleV1] = Field(default_factory=list)
    stats: CollectStatsV1 | None = None


class LiveOverlayPersonV1(BaseModel):
    """Один человек на последнем обработанном кадре IP-камеры (для UI-монитора)."""

    bbox: list[int] = Field(..., min_length=4, max_length=4)
    track_id: int | None = None
    candidate_id: str | None = None
    person_id: str | None = Field(None, description="People DB id после promote / link")
    role: Literal["employee", "candidate", "unknown"] | None = Field(
        None,
        description="employee — в базе сотрудников; candidate — кандидат без person_id; unknown — нет привязки к кандидату",
    )
    display_name: str
    first_name: str | None = None
    last_name: str | None = None
    job_title: str | None = None
    candidate_status: str | None = None


class LiveOverlayFrameV1(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    updated_at: str | None = None
    width: int = Field(0, ge=0)
    height: int = Field(0, ge=0)
    people: list[LiveOverlayPersonV1] = Field(default_factory=list)


class ExportRowV1(BaseModel):
    candidate_id: str
    first_name: str | None = None
    last_name: str | None = None
    job_title: str | None = None
    status: str
    samples_count: int = Field(..., ge=0)
    folder_path: str


class ExportResponseV1(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    rows: list[ExportRowV1]


class DemoInfoV1(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    storage_root: str
    candidates_total: int = Field(..., ge=0)
    candidates_labeled: int = Field(..., ge=0)
    candidates_unlabeled: int = Field(..., ge=0)
    candidates_rejected: int = Field(..., ge=0)
    candidates_merged: int = Field(..., ge=0)


class IPCamConfigV1(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    camera_id: str
    camera_name: str | None = None
    source_type: Literal["snapshot", "rtsp"] = "snapshot"
    snapshot_url: str | None = None
    stream_url: str | None = None
    username: str | None = None
    password: str | None = None
    auth_type: Literal["auto", "basic", "digest"] = "auto"
    verify_ssl: bool = True
    poll_interval_ms: int = Field(250, ge=50, le=600000)
    fps_limit: float = Field(6.0, ge=0.1, le=30.0)
    timeout_ms: int = Field(2500, ge=200, le=60000)
    reconnect_backoff_ms: int = Field(1500, ge=100, le=60000)


class IPCamCameraListResponseV1(BaseModel):
    """Список камер на диске; поток и collect идут по одной активной (как сейчас по потокам)."""

    schema_version: Literal["1.0"] = "1.0"
    active_camera_id: str
    cameras: list[IPCamConfigV1]


class IPCamSessionV1(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    session_id: str
    camera_id: str
    source_type: Literal["ip_camera"] = "ip_camera"
    started_at: str
    stopped_at: str | None = None
    status: Literal["running", "stopped"] = "running"
    new_candidates: int = Field(0, ge=0)
    saved_total: int = Field(0, ge=0)
    rejected_quality: int = Field(0, ge=0)
    rejected_duplicate: int = Field(0, ge=0)


class IPCamStatusV1(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    connection_state: Literal["connected", "reconnecting", "disconnected"]
    last_frame_at: str | None = None
    last_error: str | None = None
    frames_received: int = Field(0, ge=0)
    frames_failed: int = Field(0, ge=0)
    frames_processed: int = Field(0, ge=0)
    last_processed_at: str | None = None
    last_processing_ms: float | None = None
    config: IPCamConfigV1
    session: IPCamSessionV1 | None = None
    recent_candidates: list[str] = Field(default_factory=list)
    recent_samples: list[CandidateSampleV1] = Field(default_factory=list)


IdentifyItemV1.model_rebuild()
IdentifyResponseV1.model_rebuild()
