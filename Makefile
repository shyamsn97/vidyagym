.PHONY: clean clean-build clean-pyc clean-test help install lint test test-slow test-all
.DEFAULT_GOAL := help

define PRINT_HELP_PYSCRIPT
import re, sys

for line in sys.stdin:
	match = re.match(r'^([a-zA-Z_-]+):.*?## (.*)$$', line)
	if match:
		target, help = match.groups()
		print("%-20s %s" % (target, help))
endef
export PRINT_HELP_PYSCRIPT

help: ## show available targets
	@python3 -c "$$PRINT_HELP_PYSCRIPT" < $(MAKEFILE_LIST)

clean: clean-build clean-pyc clean-test ## remove all build, test, coverage and Python artifacts

clean-build: ## remove build artifacts
	rm -fr build/ dist/ .eggs/
	find . -name '*.egg-info' -exec rm -fr {} +
	find . -name '*.egg' -exec rm -f {} +

clean-pyc: ## remove Python file artifacts
	find . -name '*.pyc' -exec rm -f {} +
	find . -name '*.pyo' -exec rm -f {} +
	find . -name '*~' -exec rm -f {} +
	find . -name '__pycache__' -exec rm -fr {} +

clean-test: ## remove test and coverage artifacts
	rm -fr .tox/ .coverage coverage/ .pytest_cache

lint: ## check style and import boundaries
	ruff check vidyagym tests
	lint-imports

install: clean lint ## install package locally
	python3 -m pip install . --upgrade

test: ## run fast default unit suite
	python3 -m pytest -q

test-slow: ## run slow timing, qualification, and bridge integration tests
	python3 -m pytest -m slow -q

test-all: ## run all non-Docker, non-live-game tests
	python3 -m pytest -m "not docker and not live_game" -q
