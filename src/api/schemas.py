"""API request/response schemas."""

from pydantic import BaseModel, Field


class ClassifyRequest(BaseModel):
    title: str = Field(..., description="Job posting title", examples=["Machine Learning Engineer"])
    description: str = Field(
        ...,
        description="Job posting description text",
        examples=["We are looking for an ML Engineer to build production ML systems using PyTorch and Kubernetes."],
    )


class SkillTag(BaseModel):
    skill: str = Field(..., description="Normalized skill name")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Extraction confidence")
    primary_roles: list[str] = Field(..., description="Roles this skill is most associated with")


class ClassifyResponse(BaseModel):
    predicted_role: str = Field(..., description="Predicted role category")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Prediction confidence")
    probabilities: dict[str, float] = Field(..., description="Per-class probabilities")
    skills: list[SkillTag] = Field(default_factory=list, description="Extracted skill tags")


class BatchClassifyRequest(BaseModel):
    postings: list[ClassifyRequest] = Field(..., description="List of job postings to classify", max_length=100)


class BatchClassifyResponse(BaseModel):
    results: list[ClassifyResponse]
    count: int


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str
