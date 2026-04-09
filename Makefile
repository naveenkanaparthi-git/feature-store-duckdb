.PHONY: install lint format typecheck test test-cov clean serve

install:
	pip install -e ".[dev]"

format:
	black src/ tests/ --line-length 88

lint:
	ruff check src/ tests/ --fix

typecheck:
	mypy src/ --ignore-missing-imports --no-strict-optional

test:
	pytest tests/ -v --tb=short

test-cov:
	pytest tests/ -v --cov=src --cov-report=term-missing --cov-report=html

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null; \
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov coverage.xml .coverage

serve:
	featurestore serve --db feature_store.duckdb

check: format lint typecheck test
	@echo "All checks passed!"
