---
name: vihsd-repo-cleanup
description: >-
  Audits, reorganizes, and cleans up the ViHSD hate-speech-detection repository
  into a production-grade Python/MLOps layout without breaking imports, CI, or
  Docker builds. Use when the user asks to clean up, refactor directory structure,
  remove dead code, modernize packaging (pyproject.toml), or prepare the repo for
  portfolio/interview presentation.
---

# ViHSD Repository Cleanup & Reorganization

Execute repository cleanup in safe, verifiable phases. Never delete files or
directories without presenting the exact deletion list and receiving explicit
user confirmation.

## Target Repository Layout

```text
hate-speech-detection/
├── .agents/skills/          # Project-specific Antigravity skills
├── .github/workflows/       # CI (ruff + pytest) and Docker workflows
├── apps/                    # Runnable UI entrypoints (streamlit_app.py, gradio_app.py)
├── configs/                 # Deduplicated YAML configs (base/model/train/api/features)
├── docs/                    # Architecture specs, handbook, Archify HTML diagrams
├── notebooks/               # Colab training, evaluation, continual learning notebooks
├── results/                 # Committed benchmark JSONs and PNG charts (no raw CSVs)
├── scripts/                 # One-off & CLI utility scripts (charting, hard-example gen)
├── src/vihsd/ (or src/)     # Installable core library (api, agent, data, evaluation, export, features, models, monitoring, training, utils)
├── tests/                   # Pytest unit & integration tests
├── .dockerignore            # Exclude .venv, .hf_cache, models, data, logs, notebooks
├── .env.example             # Documented env vars (OLLAMA_ENDPOINT, HF_TOKEN, MODEL_SOURCE)
├── .gitignore               # Keep .dockerignore tracked; ignore weights, raw data, caches
├── Dockerfile
├── docker-compose.yml
├── Makefile
├── pyproject.toml           # Single source for package metadata, ruff, pytest, entrypoints
└── README.md
```

## Phase 1: Pre-Flight Audit (Read-Only)

Run a baseline diagnostic before making any changes:

1. Check lint violations (matches `.github/workflows/ci.yml`):
   `ruff check . --statistics`
2. Check test suite baseline:
   `pytest -q`
3. Scan for legacy/drifted references (`phobert`, `gemini`, `requirements-deploy`, hardcoded absolute paths `d:/` or `C:/`).
4. Identify 0-byte files, unreferenced modules (e.g., `src/evaluation/classifier.py`), and untracked cache/artifact bloat (`.hf_cache/`, `logs/`, `scratch/`).

## Phase 2: Safe Structural Cleanup Checklist

Apply changes incrementally, verifying after each group:

1. **Fix Lint & CI Blockers First**:
   - Resolve all `F821` undefined names (e.g., `pd` in `src/training/robustness_cases.py`), `F601` duplicate dictionary keys in `src/data/preprocessing.py`, `F841` unused variables, `F401` unused imports, and `F541` empty f-strings.
2. **Eliminate Dead Code & Relocate Utility Scripts**:
   - Confirm zero references before proposing removal of obsolete modules (e.g., `src/evaluation/classifier.py`) or empty artifacts (e.g., 0-byte `results/baseline_report.json`).
   - Move standalone scripts out of `scratch/` and `src/` into `scripts/` (e.g., `scratch/generate_compare_chart.py`, `src/data/generate_hard_examples.py`), replacing hardcoded absolute paths with `Path(__file__).resolve().parents[1]`.
3. **Organize Entrypoints**:
   - Group UI apps (`streamlit_app.py`, `app.py`) cleanly or expose CLI scripts via `pyproject.toml`, updating `README.md`, `Makefile`, and `Dockerfile` in lockstep.
4. **Modernize Packaging & Imports**:
   - Replace legacy `setup.py` with `pyproject.toml` (PEP 621) configuring `[tool.ruff]`, `[tool.pytest.ini_options]`, and proper package discovery.
   - Standardize imports across `src/` so the 27+ `try: from src.x ... except ImportError: from x ...` fallbacks are eliminated cleanly.
5. **Fix Build & Config Hygiene**:
   - Remove `*.dockerignore` from `.gitignore` and create `.dockerignore` excluding `.git`, `.venv`, `.hf_cache`, `models/`, `data/`, `logs/`, `notebooks/`, `scratch/`, `docs/`, `tests/`.
   - Remove broken `install-deploy` target in `Makefile` or align it with existing `requirements*.txt`.
   - Reconcile `configs/paths.yaml`, `configs/api.yaml`, `configs/model.yaml`, and `configs/train.yaml`: remove outdated `phobert_vihsd` / `gemini-2.0-flash` fields and align `src/api/app.py` description to XLM-RoBERTa TextCNN + Ollama Qwen2.5.

## Phase 3: Verification Gate

A cleanup change is complete ONLY when all checks pass:

1. `ruff check .` exits with `0` errors.
2. `pytest` passes all unit tests.
3. API smoke import succeeds:
   `python -c "from src.api.app import app; print(app.title)"`
4. `Makefile` targets match actual file paths and `Dockerfile` `COPY` directives match the updated layout.
5. No model weights (`*.safetensors`, `*.bin`, `*.pkl`), `.env`, raw CSVs, or logs are staged for git commit.
