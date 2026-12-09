# Domain-Specific SLM Fine-Tuning (`Qwen3-0.6B` + LoRA)

End-to-end pipeline to specialize **`Qwen/Qwen3-0.6B`** (~600M parameters) on domain technical documents using **unquantized LoRA supervised fine-tuning (SFT)**, automated **100-question semantic + Judge LLM evaluation**, a **modular FastAPI backend**, and a **Streamlit comparison dashboard** (closed-book inference with zero RAG).

---

## Key Results (100 Paraphrased Domain Questions)

Evaluated closed-book across **100 domain questions** (`data/eval/eval_questions_100.json`) comparing **Base `Qwen/Qwen3-0.6B`** against the **Fine-Tuned model** (`r=16`, `lora_alpha=32`, merged standalone weights):

| Metric | Base Model | Fine-Tuned Model | Delta |
| :--- | :---: | :---: | :---: |
| **BLEU** | `0.0106` | **`0.3442`** | `+0.3336` |
| **ROUGE-L** | `0.1087` | **`0.4834`** | `+0.3747` |
| **Relevance (1–5)** *(Embeddings)* | `3.09` | **`3.87`** | `+0.78` |
| **Overall Score (1–10)** *(Judge LLM)* | `2.03` | **`6.19`** | `+4.16` |
| **Accuracy (1–5)** *(Judge LLM)* | `1.36` | **`3.39`** | `+2.03` |
| **Judge Win Rate (%)** | `13.0%` | **`73.0%`** | `+60.0%` |

- **LLM Judge Head-to-Head Verdict (`qwen/qwen3.8-27b`):** **73** Fine-Tuned Won | **14** Tie | **13** Base Won
- **Error Analysis Breakdown:** `50` Accurate / On-target (`50.0%`) | `24` Factual error / hallucination (`24.0%`) | `17` Missing numeric/unit precision (`17.0%`) | `9` Too brief / incomplete (`9.0%`)

---

## End-to-End Pipeline

1. **PDF Ingestion & Chunking (`src/pipelines/ingest_and_index.py`):**
   Extracts text from 10 domain PDFs using PyMuPDF and splits it into **208 overlapping chunks** (450 words/chunk, 75-word overlap).
2. **Multi-Endpoint Synthetic QA Generation (`src/pipelines/generate_qa.py`):**
   Generates **20,506** unique domain QA pairs across 15 engineering/technical prompt passes using an async endpoint pool (`src/core/llm_client.py`) with inline normalized deduplication.
3. **Dataset Splits (`src/pipelines/format_dataset.py`):**
   Shuffles and formats the QA pairs into Qwen3 non-thinking chat format (`80 / 10 / 10`):
   - `data/final/train.jsonl` — **16,404** samples
   - `data/final/val.jsonl` — **2,050** samples
   - `data/final/test.jsonl` — **2,052** samples
4. **Unquantized LoRA Fine-Tuning (`colab/finetune_slm_colab.ipynb`):**
   Trains `Qwen/Qwen3-0.6B` on a Colab T4 GPU (`load_in_4bit=False`, `r=16`, `lora_alpha=32`, 3 epochs, `lr=1e-4`, response-only loss masking via `train_on_responses_only`), merges the LoRA weights into standalone `models/qwen3-0.6b-finetuned/` (~1.19 GB), and saves `training_history.json` + Base/Fine-Tuned answers for 100 questions.
5. **Semantic + Judge Evaluation (`src/pipelines/evaluate_with_llm.py` & `src/core/semantic_eval.py`):**
   Scores answers using **`sentence-transformers/all-MiniLM-L6-v2`** embeddings (semantic `Relevance 1–5`), **`BLEU`**, **`ROUGE-L`**, and a **Separate Judge LLM** (`Accuracy`, `Overall Score`, `Winner`, `Reason`) into `data/eval/llm_judge_report.json`.
6. **Backend API & Interactive Dashboard (`backend/` & `app/streamlit_app.py`):**
   Serves Base, Compare, and Fine-Tuned chat modes alongside live per-turn evaluation, loss curves, and error analysis.

---

## Project Structure

```text
AI/SLM-finetuning/
├── app/
│   └── streamlit_app.py              # 3-tab Streamlit UI (Chatbot, Metrics & Loss Curves, Error & Dataset Overview)
├── backend/                          # Modular 5-file FastAPI service
│   ├── main.py                       # App entrypoint, startup lifespan, and all 6 HTTP routes
│   ├── config.py                     # Project paths, stage file locations, and JSON/JSONL loaders
│   ├── schemas.py                    # Pydantic request/response models
│   ├── model_service.py              # Loads Base & Fine-Tuned Qwen3 models and runs inference
│   └── evaluation.py                 # BLEU/ROUGE-L/Embedding scoring, reference lookup, Judge LLM, & /benchmark builder
├── colab/
│   └── finetune_slm_colab.ipynb      # T4 GPU unquantized LoRA training & 100-question export notebook
├── data/
│   ├── chunks/                       # 208 PyMuPDF text chunks
│   ├── eval/                         # eval_questions_100.json, base/finetuned answers, llm_judge_report.json, training_history.json
│   └── final/{train,val,test}.jsonl  # 16,404 / 2,050 / 2,052 Qwen3 chat splits
├── models/
│   └── qwen3-0.6b-finetuned/         # Merged unquantized standalone model (~1.19 GB, gitignored)
├── src/
│   ├── core/                         # config.py, io_utils.py, llm_client.py, pdf_processor.py, semantic_eval.py
│   ├── pipelines/                    # ingest_and_index.py, generate_qa.py, format_dataset.py, generate_eval_100.py, evaluate_with_llm.py
│   └── prompts.py                    # Prompt templates & Qwen3 chat formatter
├── .gitignore
└── requirements.txt
```

---

## Quick Start (Local App)

### 1. Install Dependencies
```powershell
cd S:\GCEE-Tasks\AI\SLM-finetuning
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Start the FastAPI Backend (`http://127.0.0.1:8000`)
```powershell
cd S:\GCEE-Tasks\AI\SLM-finetuning
$env:HF_HOME = "S:\GCEE-Tasks\AI\SLM-finetuning\.hf_cache"
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Wait for `INFO: Application startup complete.`

### 3. Start the Streamlit UI (`http://localhost:8501`)
```powershell
cd S:\GCEE-Tasks\AI\SLM-finetuning
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

### Dashboard Tabs & Backend Endpoints
- **Chatbot:** Supports **Base Model Only**, **Compare (Base vs. Fine-Tuned)**, and **Fine-Tuned Assistant Only**. In Compare mode, shows side-by-side answers, the **Judge Winner | Reason** banner, matched **Ground Truth Reference** (post-generation lookup for scoring only), and `Response Length`, `BLEU`, `ROUGE-L`, `Relevance (1–5)`, `Accuracy (1–5)`, and `Overall Score (1–10)`.
- **Metrics & Loss Curves:** Summary KPI cards, 100-question comparison table, `Training & Validation Loss` chart, and sample-by-sample inspector.
- **Evaluation & Dataset Overview:** Judge head-to-head verdict, error category breakdown, low-scoring example viewer, and dataset pipeline stats.

| Endpoint | Method | Purpose |
| :--- | :---: | :--- |
| `/health` | `GET` | Model load status (`base_loaded`, `finetuned_loaded`, `model_mode`) |
| `/pipeline/stats` | `GET` | Record counts across dataset stages |
| `/pipeline/sample` | `GET` | Inspect a record from `chunks`, `raw_qa`, `train`, `val`, or `test` |
| `/benchmark` | `GET` | 100-question evaluation metrics, loss history, and error analysis |
| `/predict` | `POST` | Single-turn Base vs. Fine-Tuned prediction and scores |
| `/chat` | `POST` | Multi-turn chat supporting `base`, `fine_tuned`, and `compare` modes |

---

## Optional: Re-Run Evaluation or Data Pipeline

```powershell
# Re-score the 100-question report with local all-MiniLM-L6-v2 embeddings
.\.venv\Scripts\python.exe -m src.pipelines.evaluate_with_llm --rescore-semantic

# Re-run full Separate LLM Judge evaluation (requires endpoints.json or .env)
.\.venv\Scripts\python.exe -m src.pipelines.evaluate_with_llm
```
