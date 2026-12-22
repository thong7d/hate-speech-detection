---
name: vihsd-code-hygiene
description: >-
  Enforces directory placement, configuration consistency, privacy-safe logging,
  and CI standards for the ViHSD Vietnamese Hate Speech Detection codebase. Use
  whenever adding new modules, scripts, configs, notebooks, or refactoring code
  in hate-speech-detection.
---

# ViHSD Codebase Hygiene & Engineering Standards

Follow these project-specific conventions when adding or editing files in `hate-speech-detection/`.

## 1. File Placement Rules

| Asset Type | Required Location | Never Place In |
| :--- | :--- | :--- |
| Core library code (imported by API/UI/training) | `src/<domain>/` | Root directory, `scratch/` |
| One-off or CLI helper scripts (charts, data gen, migrations) | `scripts/` | `src/data/`, `scratch/` |
| Interactive UI apps (Streamlit, Gradio) | `apps/` (or root only if referenced by deployment target) | `src/` |
| Training / Colab experiments | `notebooks/` | `src/`, root |
| YAML configs | `configs/` | Hardcoded inside `.py` files |
| Architecture & technical docs / Archify HTML | `docs/` | Root directory (except `README.md`, `AI_CONTEXT.md`) |
| Evaluation JSON reports & charts | `results/` (no raw CSVs committed) | `scratch/`, root |
| Unit & integration tests | `tests/test_<module>.py` | `src/` |

## 2. Anti-Drift Rules (Model & Agent Consistency)

- **Active Backbone**: `XLMRobertaTextCNN` (`thong7d/vihsd-xlmr-base-hate-speech`, `use_word_segmentation: false`). Do not introduce or leave stale `PhoBERT` references in API descriptions, configs, or docstrings unless explicitly documenting historical baselines.
- **Active Tier-2 Agent**: Local/tunnelled Ollama `Qwen2.5-7B` (`OLLAMA_ENDPOINT`). Do not reference `GEMINI_API_KEY` or `gemini-*` in active serving/UI code.
- **Single Inference Class**: All serving, evaluation, and agent callers MUST use `src.models.classifier.HateSpeechClassifier` (supports `XLMRobertaTextCNN`, Temperature Scaling, and cascade thresholds `HATE >= 0.32`, `OFFENSIVE >= 0.38`). Do not create parallel inference wrappers.
- **No Hardcoded Local Paths**: Never hardcode `d:/...` or `C:/...` paths in scripts or configs; resolve paths via `src.utils.config.resolve_path` or `Path(__file__).resolve()`.

## 3. Privacy & Git Hygiene

- Never log raw user text in persistent audit logs; always hash via SHA-256 in `src/agent/moderator.py`.
- Never commit `.env`, `.hf_cache/`, `logs/`, raw `data/`, or binary weights (`*.safetensors`, `*.bin`, `*.pkl`, `*.ckpt`).
- Keep `.dockerignore` tracked and synchronized with `.gitignore` exclusions.

## 4. Pre-Commit Quality Gate

Before finishing any code modification, run:

1. `ruff check .` (must return 0 issues, especially `F821`, `F601`, `F401`).
2. `pytest` (all tests green).
3. Update `AI_CONTEXT.md` and `README.md` if top-level directories, entrypoints, or CLI commands changed.
