# Justfile for knowledge-ingest-cli

_default:
    @just --list

# Setup the project dependencies using uv
setup:
    uv sync

# Run linting checks
lint:
    uv run ruff check .

# Run tests
test:
    uv run pytest tests/

# Run the CLI application
run *args:
    uv run python src/ingest.py {{args}}
