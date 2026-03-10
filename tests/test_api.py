"""Tests for the FastAPI application."""

# Pre-load model before creating TestClient to avoid MLflow connection timeout in lifespan
import src.api.app as app_module

app_module.load_model()

from fastapi.testclient import TestClient  # noqa: E402

from src.api.app import app  # noqa: E402

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True


def test_classify_endpoint():
    response = client.post(
        "/classify",
        json={
            "title": "Machine Learning Engineer",
            "description": "Build production ML pipelines using PyTorch, Docker, and Kubernetes. "
            "Experience with MLflow and model serving required.",
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert "predicted_role" in data
    assert "confidence" in data
    assert "probabilities" in data
    assert "skills" in data
    assert data["predicted_role"] in ["ml_engineer", "data_engineer", "data_scientist"]


def test_classify_data_engineer():
    response = client.post(
        "/classify",
        json={
            "title": "Data Engineer",
            "description": "Design and maintain ETL pipelines using Apache Spark and Airflow. "
            "Experience with Snowflake, SQL, and dbt required.",
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["predicted_role"] == "data_engineer"


def test_classify_data_scientist():
    response = client.post(
        "/classify",
        json={
            "title": "Data Scientist",
            "description": "Apply statistical modeling and A/B testing to drive business decisions. "
            "Build predictive models using Scikit-learn and XGBoost. Visualize with Tableau.",
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["predicted_role"] == "data_scientist"


def test_batch_classify():
    response = client.post(
        "/batch-classify",
        json={
            "postings": [
                {
                    "title": "ML Engineer",
                    "description": "Deploy models with Kubernetes and TensorFlow Serving.",
                },
                {
                    "title": "Data Engineer",
                    "description": "Build data pipelines with Spark and Kafka.",
                },
            ]
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["count"] == 2
    assert len(data["results"]) == 2


def test_extract_skills():
    response = client.post(
        "/extract-skills",
        json={
            "title": "ML Engineer",
            "description": "Experience with PyTorch, Docker, Kubernetes, and MLflow required.",
        },
    )
    assert response.status_code == 200
    skills = response.json()
    assert isinstance(skills, list)
    skill_names = [s["skill"] for s in skills]
    assert "PyTorch" in skill_names
    assert "Docker" in skill_names


def test_classify_returns_valid_probabilities():
    response = client.post(
        "/classify",
        json={
            "title": "Engineer",
            "description": "General engineering role with Python experience.",
        },
    )
    data = response.json()
    probs = data["probabilities"]
    total = sum(probs.values())
    assert abs(total - 1.0) < 0.01
