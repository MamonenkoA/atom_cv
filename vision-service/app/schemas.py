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


IdentifyItemV1.model_rebuild()
IdentifyResponseV1.model_rebuild()
