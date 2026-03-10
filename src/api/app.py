"""
FastAPI application for job posting classification and skill extraction.

Endpoints:
    POST /classify         - Classify a single job posting
    POST /batch-classify   - Classify multiple postings
    POST /extract-skills   - Extract skill tags from text
    GET  /health           - Health check
"""

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException

from src.api.schemas import (
    BatchClassifyRequest,
    BatchClassifyResponse,
    ClassifyRequest,
    ClassifyResponse,
    HealthResponse,
    SkillTag,
)
from src.models.skill_extractor import SkillExtractor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Globals loaded at startup
# ---------------------------------------------------------------------------
MODEL = None
LABELS = None
SKILL_EXTRACTOR = None
MODEL_VERSION = "1.0.0"

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent.parent / "artifacts"
DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"


def load_model():
    """Load the trained model and skill extractor."""
    global MODEL, LABELS, SKILL_EXTRACTOR

    model_path = ARTIFACTS_DIR / "model.joblib"
    labels_path = ARTIFACTS_DIR / "labels.json"
    taxonomy_path = DATA_DIR / "skill_taxonomy.json"

    if not model_path.exists():
        logger.warning(f"Model not found at {model_path}. Run training first.")
        return False

    MODEL = joblib.load(model_path)
    logger.info(f"Model loaded from {model_path}")

    if labels_path.exists():
        with open(labels_path) as f:
            LABELS = json.load(f)
    else:
        LABELS = ["data_engineer", "data_scientist", "ml_engineer"]

    if taxonomy_path.exists():
        SKILL_EXTRACTOR = SkillExtractor(taxonomy_path)
        logger.info("Skill extractor initialized")
    else:
        logger.warning("Skill taxonomy not found. Skill extraction disabled.")

    return True


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup/shutdown lifecycle."""
    loaded = load_model()
    if loaded:
        logger.info("Application ready")
    else:
        logger.warning("Starting without model — only /health will work properly")
    yield
    logger.info("Shutting down")


app = FastAPI(
    title="Job Posting Classifier API",
    description="Classifies job postings into ML Engineer, Data Engineer, and Data Scientist roles. "
    "Extracts structured skill tags from job descriptions.",
    version=MODEL_VERSION,
    lifespan=lifespan,
)


def _predict(text: str) -> dict:
    """Run prediction on a single text input."""
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run training pipeline first.")

    # Get prediction and probabilities
    pred = MODEL.predict([text])[0]

    probs = {}
    if hasattr(MODEL, "predict_proba"):
        prob_array = MODEL.predict_proba([text])[0]
        probs = {label: round(float(p), 4) for label, p in zip(MODEL.classes_, prob_array)}
        confidence = float(max(prob_array))
    elif hasattr(MODEL[-1], "decision_function"):
        # For SVM — convert decision function to pseudo-probabilities via softmax
        decision = MODEL.decision_function([text])[0]
        exp_d = np.exp(decision - np.max(decision))
        softmax = exp_d / exp_d.sum()
        probs = {label: round(float(p), 4) for label, p in zip(MODEL.classes_, softmax)}
        confidence = float(max(softmax))
    else:
        probs = {pred: 1.0}
        confidence = 1.0

    return {
        "predicted_role": pred,
        "confidence": round(confidence, 4),
        "probabilities": probs,
    }


@app.post("/classify", response_model=ClassifyResponse, tags=["Classification"])
async def classify(request: ClassifyRequest):
    """Classify a job posting and extract skill tags."""
    text = f"{request.title} — {request.description}"
    result = _predict(text)

    skills = []
    if SKILL_EXTRACTOR:
        extracted = SKILL_EXTRACTOR.extract(text)
        skills = [
            SkillTag(skill=s.skill, confidence=s.confidence, primary_roles=s.primary_roles)
            for s in extracted
        ]

    return ClassifyResponse(**result, skills=skills)


@app.post("/batch-classify", response_model=BatchClassifyResponse, tags=["Classification"])
async def batch_classify(request: BatchClassifyRequest):
    """Classify multiple job postings in a single request."""
    results = []
    for posting in request.postings:
        text = f"{posting.title} — {posting.description}"
        result = _predict(text)

        skills = []
        if SKILL_EXTRACTOR:
            extracted = SKILL_EXTRACTOR.extract(text)
            skills = [
                SkillTag(skill=s.skill, confidence=s.confidence, primary_roles=s.primary_roles)
                for s in extracted
            ]

        results.append(ClassifyResponse(**result, skills=skills))

    return BatchClassifyResponse(results=results, count=len(results))


@app.post("/extract-skills", response_model=list[SkillTag], tags=["Skill Extraction"])
async def extract_skills(request: ClassifyRequest):
    """Extract structured skill tags from a job posting."""
    if SKILL_EXTRACTOR is None:
        raise HTTPException(status_code=503, detail="Skill extractor not initialized.")

    text = f"{request.title} — {request.description}"
    extracted = SKILL_EXTRACTOR.extract(text)
    return [
        SkillTag(skill=s.skill, confidence=s.confidence, primary_roles=s.primary_roles)
        for s in extracted
    ]


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy" if MODEL is not None else "degraded",
        model_loaded=MODEL is not None,
        version=MODEL_VERSION,
    )
