# Contributing

Thank you for your interest in contributing to feature-store-duckdb!

## Development Setup

```bash
git clone https://github.com/naveenkanaparthi-git/feature-store-duckdb.git
cd feature-store-duckdb
python -m venv .venv && source .venv/bin/activate
make install
```

## Running Tests

```bash
make test          # Run all tests
make test-cov      # Run with coverage report
make check         # Format + lint + typecheck + test
```

## Code Style

- **Black**: Line length 88, target Python 3.11
- **Ruff**: E, F, I rules
- **mypy**: `--ignore-missing-imports --no-strict-optional`
- All functions must have type hints and docstrings

## Pull Request Guidelines

1. Fork and create a feature branch
2. Add tests for new functionality
3. Run `make check` and ensure all tests pass
4. Open a PR with a clear description

## Project Structure

```
src/featurestore/
├── core/      — storage, registry, time-travel retrieval
├── models/    — Pydantic models for features and drift
├── services/  — ingestion, drift detection, serving
└── api/       — FastAPI REST endpoints
```
