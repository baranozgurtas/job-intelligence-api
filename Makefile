.PHONY: help generate train serve test lint docker-build docker-up docker-down clean

export PYTHONPATH := $(shell pwd)

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

generate:  ## Generate synthetic training data (legacy)
	PYTHONPATH=. python -m src.data.generate

preprocess:  ## Preprocess real Kaggle data from data/raw/
	PYTHONPATH=. python -m src.data.preprocess

train:  ## Train multiple models with MLflow tracking
	PYTHONPATH=. python -m src.models.train

serve:  ## Start FastAPI server locally
	PYTHONPATH=. uvicorn src.api.app:app --reload --host 0.0.0.0 --port 8000

test:  ## Run tests
	PYTHONPATH=. pytest tests/ -v

lint:  ## Run linter
	ruff check src/ tests/
	ruff format --check src/ tests/

format:  ## Auto-format code
	ruff format src/ tests/
	ruff check --fix src/ tests/

docker-build:  ## Build Docker image
	docker build -t job-classifier-api .

docker-up:  ## Start all services (API + MLflow)
	docker compose up -d

docker-down:  ## Stop all services
	docker compose down

docker-train:  ## Run training in Docker
	docker compose --profile train run trainer

clean:  ## Remove generated files
	rm -rf artifacts/ data/ mlruns/ __pycache__ .pytest_cache .ruff_cache