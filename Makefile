.PHONY: install dev lint format test run docker-build compose-up compose-down clean

install:
	pip install .

dev:
	pip install -e ".[dev]"
	pre-commit install

lint:
	ruff check src tests

format:
	ruff format src tests
	ruff check --fix src tests

test:
	pytest

run:
	uvicorn enterprise_rag.main:app --reload --host 0.0.0.0 --port 8000

docker-build:
	docker build -f docker/Dockerfile -t enterprise-rag:local .

compose-up:
	docker compose up --build -d

compose-down:
	docker compose down

clean:
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov coverage.xml
