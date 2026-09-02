.PHONY: install lint fmt test run docker clean

install:          ## install with dev extras
	pip install -e ".[dev]"

lint:             ## ruff lint + format check
	ruff check src tests
	ruff format --check src tests

fmt:              ## autoformat
	ruff format src tests
	ruff check --fix src tests

test:             ## run the test suite
	pytest --cov=agentic_router --cov-report=term-missing

run:              ## run locally
	uvicorn agentic_router.api:app --reload --app-dir src

docker:           ## build the image
	docker build -t agentic-task-router:local .

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage
