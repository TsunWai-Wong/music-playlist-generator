# Quality checks for pop-can. Run `make` to list targets.
# Every target goes through `uv run`, so it uses the project's locked venv.

RUN := uv run

.DEFAULT_GOAL := help
.PHONY: help install format format-check lint lint-fix typecheck test cov check

help: ## Show this help
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  %-14s %s\n", $$1, $$2}'

install: ## Install runtime and dev dependencies
	uv sync

format: ## Reformat all code in place
	$(RUN) ruff format .

format-check: ## Fail if any file is not formatted (no changes made)
	$(RUN) ruff format --check .

lint: ## Lint with ruff (no changes made)
	$(RUN) ruff check .

lint-fix: ## Lint and apply ruff's safe auto-fixes
	$(RUN) ruff check --fix .

typecheck: ## Type check with mypy
	$(RUN) mypy

test: ## Run the tests
	$(RUN) pytest

cov: ## Run the tests with a coverage report
	$(RUN) pytest --cov

check: format-check lint typecheck test ## Everything CI would run
