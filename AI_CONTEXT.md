# AI Context File — ViHSD Hate Speech Detection
# Generated: 2026-08-08
# Purpose: Quick context for any AI assistant or new developer entering this codebase.
# Read this FIRST before touching any code.

---

## 1. DỰ ÁN NÀY LÀM GÌ

Hệ thống kiểm duyệt nội dung mạng xã hội tiếng Việt (Vietnamese Hate Speech Detection).
- Input : một câu văn bản tiếng Việt (bình luận, post, tin nhắn)
- Output: nhãn phân loại { CLEAN | OFFENSIVE | HATE } + xác suất + lý do giải thích

Dữ liệu huấn luyện chính: ViHSD dataset (24k train / 2.7k dev / 6.6k test)
Dữ liệu Continual Learning: VLSP-2019 (chính trị, bình luận xã hội)

---

## 2. KIẾN TRÚC TỔNG QUÁT

Kiến trúc Hybrid 2-tầng (Hybrid Routing + Agentic Fallback):

```
User Input
    │
    ▼
[Preprocessing]           ← src/data/preprocessing.py
    │ Teencode norm, URL remove, Unicode NFC
    ▼
[XLM-RoBERTa Classifier]  ← src/models/classifier.py
    │ HuggingFace: thong7d/vihsd-xlmr-base-hate-speech
    │ Returns: label + confidence + probabilities
    │
    ├─ p_toxic_raw < 0.15  ──────────────► Return trực tiếp (~90% traffic)
    │
    └─ p_toxic_raw ≥ 0.15 (Borderline) ──► [Qwen2.5-7B Agent via Ollama]
                                                 ← src/agent/moderator.py
                                                 Returns: final_label + explanation (VI)
                                                     │
                                                     ▼
                                             [Audit Log]  ← SHA-256(text)[:16]
                                             logs/system_audit_log.jsonl
```

Borderline threshold: `p_toxic_raw = P(OFFENSIVE) + P(HATE) ≥ 0.15`
  (Không phải max-confidence threshold 0.35/0.65 — đọc kỹ code tại dòng 86 moderator.py)
Ollama endpoint: Env var `OLLAMA_ENDPOINT` (default: http://localhost:11434)

---

## 3. CẤU TRÚC THƯ MỤC

```
hate-speech-detection/
├── .agents/skills/               ← Workspace skills (vihsd-repo-cleanup, vihsd-code-hygiene)
├── apps/
│   ├── streamlit_app.py          ← ⭐ Admin UI (Single text + Batch CSV)
│   └── gradio_app.py             ← Gradio public demo interface
├── src/
│   ├── agent/moderator.py        ← ⭐ CORE: ContentModerator + ModerationTools
│   ├── api/
│   │   ├── app.py                ← FastAPI endpoints
│   │   ├── schema.py             ← Pydantic request/response schemas
│   │   └── dependencies.py       ← Singleton classifier loader
│   ├── models/classifier.py      ← ⭐ CORE: HateSpeechClassifier + XLMRobertaTextCNN
│   ├── training/
│   │   ├── trainer.py            ← ⭐ CORE: CustomLossTrainer (Focal + LLRD)
│   │   ├── continual_learning.py ← Sequential CL pipeline + Gatekeeper
│   │   └── train.py              ← Training entrypoint (reads configs/train.yaml)
│   ├── data/
│   │   ├── preprocessing.py      ← Text cleaning pipeline
│   │   ├── augmentation.py       ← EDA, contrastive, diacritic, robustness aug
│   │   ├── prepare_vlsp_data.py  ← VLSP-2019 + Rehearsal buffer builder
│   │   └── download.py           ← Data + model download script
│   ├── evaluation/
│   │   ├── evaluate.py           ← Full evaluation report & error analysis
│   │   ├── calibrate.py          ← Temperature Scaling & ECE calibration
│   │   └── metrics.py            ← Classification metrics & confusion matrix
│   ├── export/
│   │   └── deploy_cl_model.py    ← Hot-reload CL model từ Drive (atomic os.replace)
│   ├── features/                 ← Toxicity score + Grad-CAM / IG toxic spans
│   ├── monitoring/logging_config.py ← Structured logging setup
│   └── utils/                    ← Config loader & seeding helpers
│
├── scripts/
│   ├── generate_compare_chart.py ← Benchmark comparison plot generator
│   └── generate_hard_examples.py ← Offline hard-example generator (Gemini API)
│
├── configs/
│   ├── train.yaml                ← ⭐ Toàn bộ hyperparams training (model, loss, aug)
│   ├── paths.yaml                ← Data/artifact paths
│   ├── api.yaml                  ← API config (host, port, model source, thresholds)
│   ├── model.yaml                ← Inference model config
│   └── features.yaml             ← Explainability & toxicity score config
│
├── main.py                       ← FastAPI server entrypoint (uvicorn)
├── pyproject.toml                ← PEP 621 packaging + Ruff + Pytest config
├── Makefile                      ← Standardized dev/run/test/lint/docker targets
│
├── notebooks/
│   ├── train_colab.ipynb         ← Fine-tuning XLM-R trên Colab GPU
│   ├── cl_pipeline_colab.ipynb   ← Continual Learning pipeline
│   ├── eval_colab.ipynb          ← Colab evaluation notebook
│   └── HSD_agent.ipynb           ← Demo agent interaction
│
├── models/README.md              ← Hướng dẫn lấy model (HuggingFace / GDrive)
├── data/                         ← Raw + processed CSV/Parquet (gitignored)
├── artifacts/hate_speech_model/  ← Trained model metadata/weights local (gitignored)
├── results/                      ← Metrics JSON, plots, error analysis CSV
├── logs/
│   └── system_audit_log.jsonl    ← Privacy-safe audit log (hash only, gitignored)
│
├── .dockerignore                 ← Loại trừ .venv, .hf_cache, models, data, logs
├── Dockerfile                    ← CPU-only PyTorch image
├── docker-compose.yml
├── requirements.txt              ← Deployment (FastAPI server)
├── requirements-local.txt        ← Local Streamlit + Gradio GUI
├── requirements-train.txt        ← Training on Colab
└── requirements-dev.txt          ← Testing / linting (pytest, ruff, httpx, captum)
```

---

## 4. TECH STACK

| Layer           | Technology                                      |
|-----------------|-------------------------------------------------|
| ML Framework    | PyTorch + HuggingFace Transformers              |
| Base Model      | xlm-roberta-base (12L, 125M params)             |
| HF Hub          | thong7d/vihsd-xlmr-base-hate-speech             |
| LLM Agent       | Qwen2.5-7B-Instruct via Ollama (local)          |
| REST API        | FastAPI + Uvicorn + Pydantic v2                 |
| Admin UI        | Streamlit (thread-safe, async batch CSV)        |
| Containerize    | Docker (python:3.10-slim + torch cpu-only)      |
| Config          | YAML (OmegaConf style, loaded in train.py)      |
| Logging/Privacy | SHA-256 hash prefix, JSONL append               |
| Language detect | langdetect library                              |
| Data format     | Parquet (processed), CSV (raw)                  |
| Training env    | Google Colab A100 GPU                           |

---

## 5. LUỒNG XỬ LÝ QUAN TRỌNG

### 5.1 Single Text Inference (qua Streamlit hoặc API)
```
POST /predict { "text": "..." }
  → HateSpeechClassifier.predict(text)
      → preprocessing.clean_text(text)
      → tokenizer.encode → model.forward
      → softmax → { label, confidence, probabilities }
  → Nếu Streamlit dùng agent: ContentModerator.moderate(text)
      → ModerationTools.classify_text(text)   [Tool 1]
      → ModerationTools.detect_language(text) [Tool 2]
      → Nếu is_borderline: call Ollama Qwen2.5
      → ModerationTools.log_event(...)        [Tool 3]
```

### 5.2 Batch CSV Processing (Streamlit UI)
```
Upload CSV → threading.Thread(target=_run_batch)
  → Đọc từng chunk → gọi ContentModerator.moderate_batch()
  → Ghi progress vào InferenceProgressRegistry (shared dict)
  → Streamlit st_autorefresh mỗi 1s → update progress bar
  → Timeout fallback → về XLM-R result trực tiếp
```

### 5.3 Continual Learning Pipeline (Colab → Local)
```
[Colab GPU]
  → Clone repo từ Git branch cl-pipeline
  → Mount Google Drive /MyDrive/CL_data/ (VLSP-2019)
  → Merge VLSP + Rehearsal Buffer (2500 ViHSD stratified)
  → WeightedRandomSampler: 75% VLSP + 25% ViHSD per batch
  → Train 3 epochs, LR=1e-5
  → Gatekeeper: check ViHSD Macro F1 ≥ 63.61% (baseline - 1%)
  → Nếu PASS: zip → upload Drive → tạo CL_output.zip.success

[Local CPU]
  → deploy_cl_model.py detect .success marker
  → Extract vào model_staging_<timestamp>/
  → Load test (dry-run inference)
  → os.replace() atomic rename (3-retry loop)
  → Hot-reload: set is_reloading=True → release lock → gc.collect()
  → Update active_version.json
```

### 5.4 Training từ đầu (Colab)
```
notebooks/train_colab.ipynb
  → Load configs/train.yaml
  → CustomLossTrainer(
        loss=FocalLoss(gamma=2.0) fallback CrossEntropy+LabelSmoothing(0.1),
        LLRD: LR × 0.95^k per layer,
        class_weights: {CLEAN:1.0, OFFENSIVE:1.9, HATE:1.5},
        augmentation: EDA + contrastive + diacritic + robustness
     )
  → Best metric: balanced_critical_f1
  → Export → push to HuggingFace Hub
```

---

## 6. FILE / MODULE CẦN CHÚ Ý ĐẶC BIỆT

| File | Lý do |
|------|-------|
| `src/agent/moderator.py` | Toàn bộ routing logic, tool definitions, Ollama call, audit log |
| `src/models/classifier.py` | HateSpeechClassifier — singleton, thread-safe, hỗ trợ hot-reload |
| `src/training/trainer.py` | CustomLossTrainer — Focal Loss impl, LLRD optimizer, augmentation pipeline |
| `apps/streamlit_app.py` | UI chính — threading, session state, InferenceProgressRegistry |
| `configs/train.yaml` | Single source of truth cho hyperparams — chỉnh ở đây, không hardcode |
| `src/export/deploy_cl_model.py` | CL deployment — atomic file ops, Windows os.replace(), deadlock prevention |
| `logs/system_audit_log.jsonl` | Privacy audit log — KHÔNG chứa raw text, chỉ chứa SHA-256[:16] |

---

## 7. QUY ƯỚC CODE, NAMING, API

### Naming Conventions
- Classes  : PascalCase — `HateSpeechClassifier`, `ContentModerator`, `ModerationTools`
- Functions: snake_case — `classify_text()`, `log_event()`, `moderate_batch()`
- Constants: UPPER_SNAKE — `SYSTEM_PROMPT_SINGLE`, `BORDERLINE_LOW`
- Files    : snake_case — `moderator.py`, `preprocessing.py`
- Config keys: snake_case trong YAML

### Labels (3 lớp cố định)
```python
LABELS = ["CLEAN", "OFFENSIVE", "HATE"]
# ID mapping: CLEAN=0, OFFENSIVE=1, HATE=2
```
KHÔNG THAY ĐỔI thứ tự này — ảnh hưởng trực tiếp tới model weights.

### API Contracts (FastAPI)
```
GET  /health        → { "status": "ok" }
GET  /ready         → { "ready": bool, "model_loaded": bool, "error": str|null }
GET  /metadata      → { "metadata": { model_version, labels, ... } }
POST /predict       → { "text": str, "language": str|null }
                    ← { "label": str, "confidence": float, "probabilities": {...} }
POST /predict-batch → { "texts": [str] }
                    ← { "results": [ { ...predict output... } ] }
```

### Environment Variables (.env)
```
MODEL_SOURCE=huggingface|local
HF_REPO_ID=thong7d/vihsd-xlmr-base-hate-speech
OLLAMA_ENDPOINT=http://localhost:11434
BORDERLINE_LOW=0.35      ← (legacy, logic thực tế dùng p_toxic_raw ≥ 0.15)
BORDERLINE_HIGH=0.65     ← (legacy)
OLLAMA_TIMEOUT=10.0
OLLAMA_MODEL=qwen2.5:7b-instruct
```
KHÔNG hardcode credentials — dùng python-dotenv load từ .env

### Audit Log Schema (JSONL)
```json
{
  "timestamp": "2026-08-08T01:30:00Z",
  "text_hash": "a3f9c2d1b4e7f812",  ← SHA-256(raw_text)[:16], KHÔNG có raw text
  "text_length": 45,
  "language": "vi",
  "label": "HATE",
  "confidence": 0.48,
  "action": "flagged",
  "reason": "Mỉa mai nhắm vào nhóm dân tộc",
  "agent_processed": "YES"
}
```

### Config Loading
- Tất cả hyperparams đọc từ `configs/train.yaml` qua OmegaConf / PyYAML
- Không hardcode learning rate, batch size, threshold trong Python code
- Thresholds LLM routing đọc từ env vars (`BORDERLINE_LOW`, `BORDERLINE_HIGH`)

### Requirements (4 môi trường tách biệt)
```
requirements.txt        → Production FastAPI server (Docker)
requirements-local.txt  → Local Streamlit GUI
requirements-train.txt  → Colab training (torch + HF Trainer)
requirements-dev.txt    → pytest, ruff, httpx, captum
```
KHÔNG trộn lẫn — đặc biệt torch GPU vs CPU xung đột nhau.

---

## 8. NHỮNG ĐIỀU DỄ GÂY NHẦM LẪN

1. **Borderline threshold**: Trong code thực tế dùng `p_toxic_raw ≥ 0.15`
   (tổng P(OFFENSIVE) + P(HATE)), KHÔNG phải max-confidence [0.35, 0.65].
   Hai env vars `BORDERLINE_LOW/HIGH` là legacy từ docs/report.

2. **Focal Loss vs Cross-Entropy**: Trong CL pipeline, khi bật Label Smoothing
   (α=0.15), code TỰ ĐỘNG fallback về CE loss để tránh xung đột toán học.
   Xem `src/training/trainer.py` phần `compute_loss`.

3. **TextCNN**: Class `XLMRobertaTextCNN` tồn tại trong `src/models/classifier.py`
   nhưng KHÔNG được dùng trong inference/deployment. Chỉ dùng standard
   `XLMRobertaForSequenceClassification` head.

4. **Entrypoints**: `main.py` ở root chạy FastAPI (`uvicorn`).
   `apps/streamlit_app.py` chạy Admin Dashboard và `apps/gradio_app.py` chạy Gradio demo.

5. **Model load**: `HateSpeechClassifier` là singleton (loaded once tại startup).
   Thread-safety qua `threading.Lock`. Trong quá trình hot-reload CL model,
   `is_reloading=True` → các predict call trả về `{"label": "CLEAN", "confidence": 1.0}`
   kèm note, KHÔNG block.

6. **Docker Image**: Dùng `torch` CPU-only wheel để giữ image < 1GB.
   Nếu cần GPU inference thì phải đổi base image và torch wheel URL.
