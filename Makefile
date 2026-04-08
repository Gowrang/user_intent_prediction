PYTHON ?= python3
VENV := venv
VENV_PYTHON := $(VENV)/bin/python
VENV_PIP := $(VENV)/bin/pip
VENV_UVICORN := $(VENV)/bin/uvicorn

.PHONY: help setup train run test

help:
	@echo "Targets:"
	@echo "  make setup  - create venv and install dependencies"
	@echo "  make train  - generate synthetic data and train model"
	@echo "  make run    - start FastAPI server on http://localhost:8000"
	@echo "  make test   - run API validation script (server must be running)"

setup:
	@test -d $(VENV) || $(PYTHON) -m venv $(VENV)
	@$(VENV_PIP) install -r requirements.txt

train:
	@cd src && ../$(VENV_PYTHON) train.py --generate-data

run:
	@test -d $(VENV) || (echo "Run 'make setup' first." && exit 1)
	@test -f models/classifier.joblib || (echo "Model not found. Running training..." && cd src && ../$(VENV_PYTHON) train.py --generate-data)
	@cd src && ../$(VENV_UVICORN) app:app --reload --host 0.0.0.0 --port 8000

test:
	@test -d $(VENV) || (echo "Run 'make setup' first." && exit 1)
	@$(VENV_PYTHON) tests/test_api.py
