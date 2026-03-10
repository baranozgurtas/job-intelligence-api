# MLOps Job Classifier

ML-powered API that classifies job postings into **ML Engineer**, **Data Engineer**, and **Data Scientist** roles and extracts structured skill tags.

Built as an end-to-end MLOps showcase: model training pipeline → experiment tracking → containerized API serving → CI/CD.

## Architecture

```
┌─────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  Synthetic   │────▶│  Training        │────▶│  MLflow         │
│  Data Gen    │     │  Pipeline        │     │  Tracking +     │
│              │     │  (TF-IDF + LR)   │     │  Model Registry │
└─────────────┘     └──────────────────┘     └─────────────────┘
                           │
                           ▼
┌─────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  Streamlit   │────▶│  FastAPI         │◀───▶│  Skill          │
│  Demo UI     │     │  Serving Layer   │     │  Extractor      │
│  :8501       │     │  /classify       │     │  (Taxonomy)     │
└─────────────┘     │  /extract-skills │     └─────────────────┘
                    │  /batch-classify │
                    └──────────────────┘
                           │
                    ┌──────────────────┐
                    │  Docker +        │
                    │  docker-compose  │
                    │  CI/CD (GH Act.) │
                    └──────────────────┘
```

## Tech Stack

| Component | Technology |
|---|---|
| API Framework | FastAPI + Pydantic v2 |
| Demo UI | Streamlit |
| ML Pipeline | Scikit-learn (TF-IDF + Logistic Regression) |
| Experiment Tracking | MLflow (tracking + model registry) |
| Containerization | Docker + docker-compose |
| CI/CD | GitHub Actions (lint → test → build → push) |
| Testing | Pytest + pytest-asyncio |
| Linting | Ruff |

## Quick Start

### Local Development

```bash
# Install dependencies
pip install -r requirements.txt -r requirements-dev.txt

# Generate data → Train model → Start API
make generate
make train
make serve
```

### Docker

```bash
# Start full stack: API + MLflow + Streamlit UI
docker compose up -d

# → Streamlit UI: http://localhost:8501
# → FastAPI Docs: http://localhost:8000/docs
# → MLflow UI:    http://localhost:5000

# Or run training first
docker compose --profile train run trainer
docker compose up -d
```

### API Usage

```bash
# Classify a job posting
curl -X POST http://localhost:8000/classify \
  -H "Content-Type: application/json" \
  -d '{
    "title": "Machine Learning Engineer",
    "description": "Build production ML pipelines using PyTorch and Kubernetes. Experience with MLflow required."
  }'

# Response:
# {
#   "predicted_role": "ml_engineer",
#   "confidence": 0.92,
#   "probabilities": {"ml_engineer": 0.92, "data_engineer": 0.04, "data_scientist": 0.04},
#   "skills": [
#     {"skill": "PyTorch", "confidence": 0.8, "primary_roles": ["ml_engineer"]},
#     {"skill": "Kubernetes", "confidence": 0.8, "primary_roles": ["ml_engineer"]},
#     {"skill": "MLflow", "confidence": 0.8, "primary_roles": ["ml_engineer"]}
#   ]
# }

# Extract skills only
curl -X POST http://localhost:8000/extract-skills \
  -H "Content-Type: application/json" \
  -d '{
    "title": "Data Engineer",
    "description": "Design ETL pipelines with Apache Spark, Airflow, and dbt."
  }'

# Batch classification
curl -X POST http://localhost:8000/batch-classify \
  -H "Content-Type: application/json" \
  -d '{"postings": [{"title": "ML Engineer", "description": "..."}, {"title": "DE", "description": "..."}]}'

# Health check
curl http://localhost:8000/health
```

## Project Structure

```
mlops-job-classifier/
├── src/
│   ├── api/
│   │   ├── app.py              # FastAPI application
│   │   └── schemas.py          # Pydantic request/response models
│   ├── data/
│   │   └── generate.py         # Synthetic data generator
│   ├── models/
│   │   ├── train.py            # Training pipeline + MLflow tracking
│   │   └── skill_extractor.py  # Taxonomy-based skill extraction
│   └── utils/
├── tests/
│   ├── test_api.py
│   ├── test_data.py
│   └── test_skill_extractor.py
├── configs/
│   └── train_config.yaml       # Training hyperparameters
├── .github/workflows/
│   └── ci.yml                  # CI/CD pipeline
├── Dockerfile
├── Dockerfile.streamlit
├── streamlit_app.py            # Demo UI
├── docker-compose.yml
├── Makefile
├── pyproject.toml
└── requirements.txt
```

## MLflow Experiment Tracking

Access the MLflow UI at `http://localhost:5000` when running via docker-compose.

The training pipeline logs:
- **Parameters**: classifier type, TF-IDF config, train/test split sizes
- **Metrics**: accuracy, F1 (macro/weighted), precision, recall, CV scores
- **Artifacts**: trained model, classification report
- **Model Registry**: production-ready model versioning

## Model Details

- **Input**: Job posting title + description (free text)
- **Output**: Role classification (3 classes) + skill tags with confidence scores
- **Approach**: TF-IDF vectorization (unigrams + bigrams, 10K features) → Logistic Regression (multinomial)
- **Cross-validation**: 5-fold stratified, F1 macro scoring

## Development

```bash
make lint      # Check code style
make format    # Auto-format
make test      # Run test suite
make help      # Show all commands
```
