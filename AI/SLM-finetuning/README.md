# Domain-Specific SLM Fine-Tuning (`Qwen3-0.6B` + QLoRA)

End-to-end synthetic dataset generation, QLoRA supervised fine-tuning (SFT), benchmark evaluation, and interactive chatbot UI specializing **`Qwen/Qwen3-0.6B`** (~600M parameters) on domain-specific oil & gas methane technical guidance documents.

---

## Key Results (500 Held-Out Test Samples)

Evaluated on `500` samples from `data/final/test.jsonl` using non-thinking inference (`enable_thinking=False`, `temperature=0.7`, `top_p=0.8`, `top_k=20`, `max_new_tokens=256`):

| Metric | Base Model (`Qwen3-0.6B`) | Fine-Tuned (`QLoRA r=32`) | Delta |
| :--- | :---: | :---: | :---: |
| **BLEU** | `0.0125` | **`0.4230`** | `+0.4105` |
| **ROUGE-1** | `0.1457` | **`0.6032`** | `+0.4575` |
| **ROUGE-2** | `0.0545` | **`0.4653`** | `+0.4108` |
| **ROUGE-L** | `0.1165` | **`0.5707`** | `+0.4542` |
| **Relevance (1–5)** | `2.60` (`2.6045`) | **`3.59`** (`3.5933`) | `+0.99` (`+0.9888`) |

### Error Analysis Breakdown (`500` Test Samples)

| Category | Count | Share |
| :--- | :---: | :---: |
| Accurate / On-target | `310` | `62.0%` |
| Partial / low phrasing overlap | `109` | `21.8%` |
| Missing numeric/unit precision | `52` | `10.4%` |
| Too brief / incomplete | `22` | `4.4%` |
| Over-verbose / off-topic | `7` | `1.4%` |

---

## Architecture & Data Funnel

1. **PDF Ingestion & Chunking (`src/pipelines/ingest_and_index.py`):**
   - Extracts text page-by-page using PyMuPDF from 10 domain technical guidance PDFs (`data/raw_pdfs/ogmp/`).
   - Splits into **208 chunks** (`450` words/chunk, `75`-word overlap) stored in `data/chunks/ogmp_chunks.jsonl`.
2. **15-Pass Multi-Endpoint QA Generation (`src/pipelines/generate_qa.py`):**
   - Async endpoint pool (`src/core/llm_client.py`) queries OpenAI-compatible APIs across **15 distinct engineering/regulatory angle passes** (`mechanisms`, `equations`, `measurement`, `mitigation`, `calculations`, `comparisons`, `troubleshooting`, plus audit/verification, edge cases, and cross-TGD mapping).
   - Supports resume/check-pointing, automatic `429` cooldown rotation across endpoints, and in-memory question deduplication.
   - Produced **20,506** unique raw QA pairs (`data/raw_qa/ogmp_raw_qa.jsonl`).
3. **Deduplication & Qwen3 Chat Formatting (`src/pipelines/format_dataset.py`):**
   - Deterministically deduplicates using normalized alphanumeric question keys (`data/curated_qa/ogmp_curated_qa.jsonl`, **20,506** pairs).
   - Shuffles (`seed=42`) and creates **80 / 10 / 10** splits formatted with Qwen3 non-thinking chat tags (`<|im_start|>`, `<think>\n\n</think>\n\n`):
     - `data/final/train.jsonl`: **16,404** rows (`80%`)
     - `data/final/val.jsonl`: **2,050** rows (`10%`)
     - `data/final/test.jsonl`: **2,052** rows (`10%`)
4. **QLoRA Training & Evaluation (`colab/finetune_slm_colab.ipynb`):**
   - Fine-tuned `unsloth/Qwen3-0.6B-unsloth-bnb-4bit` on Google Colab T4 GPU with response-only loss masking (`train_on_responses_only`).
   - Exports the LoRA adapter (`models/qwen3-0.6b-lora/`) and evaluation artifacts (`data/eval/`).
5. **FastAPI Backend & Streamlit Dashboard (`backend/main.py`, `app/streamlit_app.py`):**
   - Serves live inference in **Base Model Only** (via PEFT `model.disable_adapter()`), **Compare (Base vs. Fine-Tuned)**, and **Fine-Tuned Assistant Only** modes alongside corpus metrics, loss curves, error analysis, and dataset inspection.

---

## Source Corpus (`data/raw_pdfs/ogmp/`)

1. `2017_OGMP-Appendix-A_CCAC.pdf` — Emissions Surveys, Detection & Quantification Equipment
2. `2017_OGMP-TGD1-Pneumatic-controls-and-pumps_CCAC.pdf`
3. `2017_OGMP-TGD2-Fugitives_CCAC.pdf`
4. `2017_OGMP-TGD3-Centrifugal-Compressors_CCAC.pdf`
5. `2017_OGMP-TGD4-Reciprocating-Compressors_CCAC.pdf`
6. `2017_OGMP-TGD5-Glycol-Dehydrators_CCAC.pdf`
7. `2017_OGMP-TGD6-Storage-Tanks_CCAC.pdf`
8. `2017_OGMP-TGD7-Liquids-unloading_CCAC.pdf`
9. `2017_OGMP-TGD8-Well-completions_CCAC.pdf`
10. `2017_OGMP-TGD9-Casinghead-venting_CCAC.pdf`

---

## Repository Structure

```text
AI/SLM-finetuning/
├── app/
│   └── streamlit_app.py              # 3-tab Streamlit Chatbot, Metrics & Error Analysis UI
├── backend/
│   └── main.py                       # FastAPI inference, benchmarking & pipeline stats API
├── colab/
│   └── finetune_slm_colab.ipynb      # T4 GPU QLoRA SFT, baseline preview & evaluation notebook
├── data/
│   ├── chunks/ogmp_chunks.jsonl      # 208 PyMuPDF text chunks (450w, 75w overlap)
│   ├── curated_qa/                   # Deduplicated QA pairs (gitignored)
│   ├── eval/                         # baseline/finetuned outputs, training_history.json, eval_report.json
│   ├── final/{train,val,test}.jsonl  # 16,404 / 2,050 / 2,052 Qwen3 chat splits
│   ├── raw_pdfs/ogmp/                # 10 domain technical guidance PDFs (gitignored)
│   └── raw_qa/                       # Multi-pass generated raw QA records (gitignored)
├── models/
│   └── qwen3-0.6b-lora/              # Trained QLoRA adapter (r=32, lora_alpha=64, gitignored)
├── src/
│   ├── core/
│   │   ├── config.py                 # PipelineConfig, endpoints.json & .env loader
│   │   ├── io_utils.py               # JSONL I/O and normalized question deduplication
│   │   ├── llm_client.py             # Async multi-endpoint client pool with 429 cooldown rotation
│   │   └── pdf_processor.py          # PyMuPDF PDF extraction & word-window chunking
│   ├── pipelines/
│   │   ├── ingest_and_index.py       # Step 1: PDF -> chunked JSONL
│   │   ├── generate_qa.py            # Step 2: 15-pass synthetic QA generation
│   │   └── format_dataset.py         # Step 3: Deduplication & 80/10/10 Qwen3 split export
│   └── prompts.py                    # 15 QA generation angle prompts & Qwen3 chat formatter
├── endpoints.json                    # Local multi-endpoint LLM pool config (gitignored)
├── .env                              # Environment secrets / fallback endpoint config (gitignored)
├── .gitignore
└── requirements.txt
```

---

## Setup & Installation

### 1. Create Virtual Environment & Install Dependencies

```powershell
cd S:\GCEE-Tasks\AI\SLM-finetuning
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

For local model inference in `backend/main.py`, also ensure `torch`, `transformers`, `peft`, and `accelerate` are installed in `.venv` (CPU or CUDA PyTorch depending on your hardware).

### 2. Configure API Endpoints (Only Required to Re-Run QA Generation)

Create `endpoints.json` in `S:\GCEE-Tasks\AI\SLM-finetuning\` (gitignored) for multi-endpoint generation:

```json
{
  "endpoints": [
    {
      "name": "endpoint_01",
      "base_url": "https://api.groq.com/openai/v1",
      "api_key": "PASTE_YOUR_API_KEY",
      "model": "openai/gpt-oss-120b",
      "max_concurrency": 1,
      "request_delay_sec": 3.0
    }
  ]
}
```

Alternatively, `.env` supports single-endpoint fallback via `GENERATOR_API_KEY`, `GENERATOR_BASE_URL`, `GENERATOR_MODEL`, and `REQUEST_DELAY_SEC`.

---

## Running the Data Pipeline (Optional Reproduction)

1. **Chunk the OGMP PDFs** (`data/chunks/ogmp_chunks.jsonl`):
   ```powershell
   .\.venv\Scripts\python.exe -m src.pipelines.ingest_and_index --pdf_dir data/raw_pdfs/ogmp --group ogmp
   ```
2. **Verify configured API endpoints:**
   ```powershell
   .\.venv\Scripts\python.exe -m src.pipelines.generate_qa --list-models
   ```
3. **Generate 15-pass QA pairs** (`data/raw_qa/ogmp_raw_qa.jsonl`):
   ```powershell
   .\.venv\Scripts\python.exe -m src.pipelines.generate_qa --group ogmp --passes 15 --pairs-per-pass 10 --target-qa 20500
   ```
4. **Deduplicate and build 80 / 10 / 10 splits** (`data/final/{train,val,test}.jsonl`):
   ```powershell
   .\.venv\Scripts\python.exe -m src.pipelines.format_dataset --group ogmp
   ```

---

## Fine-Tuning on Google Colab (`colab/finetune_slm_colab.ipynb`)

1. Open `colab/finetune_slm_colab.ipynb` in Google Colab with a **T4 GPU** runtime.
2. Place `train.jsonl`, `val.jsonl`, and `test.jsonl` from `data/final/` into `/content/`.
3. Run the notebook cells sequentially:
   - **Pre-training baseline:** Generates `baseline_outputs.jsonl` on up to `500` test samples (`MAX_EVAL_SAMPLES = 500`) and previews sample base QA outputs + baseline `BLEU` / `ROUGE` / `Relevance` metrics.
   - **QLoRA SFT hyperparameters:**
     - Base model: `unsloth/Qwen3-0.6B-unsloth-bnb-4bit` (`MAX_SEQ_LENGTH = 2048`)
     - LoRA: `r = 32`, `lora_alpha = 64`, `lora_dropout = 0.05`, all 7 linear projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`)
     - Training: `num_train_epochs = 3`, `per_device_train_batch_size = 2`, `gradient_accumulation_steps = 8` (effective batch `16`), `learning_rate = 1e-4`, cosine LR schedule, `warmup_ratio = 0.05`, `optim = "adamw_8bit"`, `weight_decay = 0.01`, `eval_steps = 200`, `save_steps = 200`, `load_best_model_at_end = True` (`metric_for_best_model = "eval_loss"`)
     - Loss masking: `train_on_responses_only` (`<|im_start|>user\n` / `<|im_start|>assistant\n`)
   - **Export:** Downloads `/content/colab_slm_artifacts.zip`.
4. Extract `colab_slm_artifacts.zip` locally:
   - Place `qwen3-0.6b-lora/` at `models/qwen3-0.6b-lora/`.
   - Place `baseline_outputs.jsonl`, `finetuned_outputs.jsonl`, `training_history.json`, and `eval_report.json` in `data/eval/`.

---

## Running the Local Chatbot & Evaluation Dashboard

`backend/main.py` defaults `HF_HOME` to `S:\hf_cache` and automatically falls back to `.hf_cache/` inside the project directory if `S:\hf_cache` is not writable.

### Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000`)

```powershell
cd S:\GCEE-Tasks\AI\SLM-finetuning
$env:HF_HOME = "S:\GCEE-Tasks\AI\SLM-finetuning\.hf_cache"
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Wait for `INFO: Application startup complete.`

### Terminal 2 — Streamlit UI (`http://localhost:8501`)

```powershell
cd S:\GCEE-Tasks\AI\SLM-finetuning
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

### UI Tabs & Chat Modes

- **OGMP Chatbot:**
  - **Base Model Only (`mode="base"`):** Runs untuned `Qwen/Qwen3-0.6B` (using `model.disable_adapter()` when an adapter is attached).
  - **Compare (Base vs. Fine-Tuned) (`mode="compare"`):** Side-by-side comparison with per-turn latency, word count, and ground-truth reference metrics when matching `test.jsonl`.
  - **Fine-Tuned Assistant Only (`mode="fine_tuned"`):** Single-model inference using `models/qwen3-0.6b-lora`.
  - Includes **Ask sample** and **Shuffle QA** controls drawing random prompts from `data/final/test.jsonl`.
- **Metrics & Loss Curves:** Corpus `BLEU`, `ROUGE-1`, `ROUGE-2`, `ROUGE-L`, `Relevance (1–5)`, training/validation loss chart, and index-level test inspection.
- **Error Analysis & Dataset Overview:** Error category breakdown, lowest-scoring test examples inspector, dataset funnel metrics, and raw JSON stage viewer.

### Backend API Endpoints

| Endpoint | Method | Description |
| :--- | :---: | :--- |
| `/health` | `GET` | Model/device readiness (`base_loaded`, `adapter_loaded`, `load_reason`) |
| `/pipeline/stats` | `GET` | Record counts and schema keys across all dataset stages |
| `/pipeline/sample` | `GET` | Inspect a record by `stage` (`chunks`, `raw_qa`, `curated_qa`, `train`, `val`, `test`) and `index` |
| `/benchmark` | `GET` | Corpus metrics, training history, error analysis, and indexed test sample comparison |
| `/predict` | `POST` | Single-turn side-by-side base vs. fine-tuned prediction + metrics |
| `/chat` | `POST` | Multi-turn chat supporting `mode` = `"base"`, `"fine_tuned"`, or `"compare"` |

---

## Scope & Limitations

- Because this is a pure **0.6B parameter SFT** model without retrieval-augmented generation (RAG), it learns domain engineering concepts, reporting workflows, and concise technical terminology effectively (`ROUGE-L 0.5707`, `Relevance 3.59/5`), while rare one-off citations or isolated numeric thresholds (`10.4%` error share) can still drift unless paired with RAG over `data/chunks/ogmp_chunks.jsonl`.
