import requests
import streamlit as st

DEFAULT_API_URL = "http://127.0.0.1:8000"
UVICORN_CMD = ".\\.venv\\Scripts\\uvicorn.exe backend.main:app --host 127.0.0.1 --port 8000"

STAGE_OPTIONS = {
    "Chunks": "chunks",
    "Raw QA": "raw_qa",
    "Curated QA": "curated_qa",
    "Final Train Split": "train",
    "Final Test Split": "test",
}


def api_get(base_url: str, path: str, params: dict | None = None, timeout: float = 10.0) -> dict:
    resp = requests.get(f"{base_url.rstrip('/')}{path}", params=params, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def api_post(base_url: str, path: str, payload: dict, timeout: float = 120.0) -> dict:
    resp = requests.post(f"{base_url.rstrip('/')}{path}", json=payload, timeout=timeout)
    if resp.status_code == 503:
        detail = resp.json().get("detail", "Model adapter is not loaded on the backend.")
        raise RuntimeError(detail)
    resp.raise_for_status()
    return resp.json()


@st.cache_data(ttl=60)
def fetch_test_questions(base_url: str, test_count: int) -> list[str]:
    limit = min(test_count, 15)
    questions: list[str] = []
    for idx in range(limit):
        data = api_get(base_url, "/pipeline/sample", params={"stage": "test", "index": idx})
        msgs = data.get("record", {}).get("messages", [])
        user_msg = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
        if user_msg:
            questions.append(user_msg)
    return questions


def render_header() -> None:
    st.title("Closed-Book SLM Fine-Tuning (Qwen3-0.6B)")
    st.caption(
        "Model: Qwen/Qwen3-0.6B (~600M params, ~0.5 GB INT4 / ~1.5 GB FP16) "
        "| Method: QLoRA SFT | Inference: Standalone (no runtime RAG)"
    )
    st.code(
        "Track A (Offline Data): PDFs -> Chunks + FAISS Grounding -> Groq QA Gen -> LLM Judge & Dedup -> JSONL Splits (80/10/10)\n"
        "Track B (SLM Training): Qwen3-0.6B Base -> 3-Epoch QLoRA SFT -> Base vs. Fine-Tuned ROUGE Eval & Inference",
        language="text",
    )


def render_pipeline_tab(api_url: str, stats: dict) -> None:
    st.caption("Overview of the offline data curation funnel and the 80/10/10 closed-book dataset splits.")

    cols = st.columns(5)
    cols[0].metric("General chunks", f"{stats['general_chunks']:,}")
    cols[1].metric("Raw QA pairs", f"{stats['raw_qa']:,}")
    cols[2].metric("Curated QA pairs", f"{stats['curated_qa']:,}")
    cols[3].metric(
        "Final splits (train/val/test)",
        f"{stats['train']} / {stats['val']} / {stats['test']}",
    )
    cols[4].metric("OGMP chunks ready", f"{stats['ogmp_chunks']:,}")

    funnel_rows = [
        {"Stage": "1. PDF Chunking (general)", "Records": f"{stats['general_chunks']:,}", "Notes": "Word-window chunks from 10 general PDFs"},
        {"Stage": "2. Raw QA Generation", "Records": f"{stats['raw_qa']:,}", "Notes": "Synthetic QA pairs generated per chunk"},
        {"Stage": "3. Judge & Deduplication", "Records": f"{stats['curated_qa']:,}", "Notes": "Grounding filter, LLM audit, and FAISS dedup"},
        {"Stage": "4. Final Splits (80/10/10)", "Records": f"{stats['train']} / {stats['val']} / {stats['test']}", "Notes": "Closed-book system + question + answer"},
        {"Stage": "5. OGMP Chunks Ready", "Records": f"{stats['ogmp_chunks']:,}", "Notes": "Indexed chunks ready for OGMP QA generation"},
    ]
    st.table(funnel_rows)

    stage_label = st.selectbox("Inspect pipeline stage", list(STAGE_OPTIONS.keys()))
    stage_key = STAGE_OPTIONS[stage_label]
    total_for_stage = stats["stages"].get(stage_key, {}).get("count", 0)
    if total_for_stage == 0:
        st.info(f"No records available for stage '{stage_label}'.")
        return

    row_idx = int(
        st.number_input(
            f"Row index (0 to {total_for_stage - 1})",
            min_value=0,
            max_value=total_for_stage - 1,
            value=0,
            step=1,
        )
    )
    sample = api_get(api_url, "/pipeline/sample", params={"stage": stage_key, "index": row_idx})
    record = sample["record"]

    if "messages" in record:
        msgs = record["messages"]
        user_q = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
        asst_a = next((m.get("content", "") for m in msgs if m.get("role") == "assistant"), "")
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Question")
            st.write(user_q)
        with c2:
            st.subheader("Target Answer")
            st.write(asst_a)
    elif "question" in record and "answer" in record:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Question")
            st.write(record["question"])
        with c2:
            st.subheader("Answer")
            st.write(record["answer"])

    st.caption("Raw JSON record")
    st.json(record)


def render_benchmark_tab(api_url: str) -> None:
    st.caption("Base Qwen3-0.6B vs. 3-epoch QLoRA fine-tuned model evaluated on the held-out test split.")

    bench = api_get(api_url, "/benchmark", params={"index": 0})
    if not bench["eval_files_found"]:
        st.info(
            "Local baseline_outputs.jsonl and finetuned_outputs.jsonl were not found on the backend. "
            "Showing recorded Colab sandbox scores."
        )

    table_rows = [
        {
            "Metric": row["metric"],
            "Base Model": row["base_model"],
            "Fine-Tuned Model": row["fine_tuned_model"],
            "Delta": row["delta"],
        }
        for row in bench["rouge_metrics"]
    ]
    st.table(table_rows)

    if bench["eval_files_found"] and bench["total_samples"] > 0:
        sample_idx = int(
            st.number_input(
                f"Test sample index (0 to {bench['total_samples'] - 1})",
                min_value=0,
                max_value=bench["total_samples"] - 1,
                value=0,
                step=1,
            )
        )
        detail = api_get(api_url, "/benchmark", params={"index": sample_idx})
        sample = detail["sample"]
        st.write(f"Question: {sample['question']}")

        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader("Ground Truth")
            st.write(sample["ground_truth"])
        with c2:
            st.subheader("Base Model")
            st.write(sample["base_answer"])
        with c3:
            st.subheader("Fine-Tuned Model")
            st.write(sample["fine_tuned_answer"])


def render_inference_tab(api_url: str, health: dict, stats: dict) -> None:
    st.caption("Side-by-side closed-book generation served by the FastAPI backend (Base vs. Fine-Tuned).")

    test_questions = fetch_test_questions(api_url, stats["test"])
    options = test_questions + ["Custom question"]
    selected = st.selectbox("Select test prompt or enter custom question", options)
    default_prompt = "" if selected == "Custom question" else selected
    prompt = st.text_area("Question", value=default_prompt, height=100, key=f"prompt_{selected}")

    adapter_loaded = bool(health.get("adapter_loaded"))
    generate_clicked = st.button("Generate", disabled=not adapter_loaded)

    if not adapter_loaded:
        st.info(
            f"Adapter is not loaded on backend (expected path: {health.get('adapter_path', 'models/qwen3-0.6b-lora')})."
        )
        return

    if generate_clicked:
        if not prompt.strip():
            st.info("Enter a question before generating.")
            return

        try:
            with st.spinner("Running Base and Fine-Tuned inference via FastAPI..."):
                result = api_post(api_url, "/predict", {"question": prompt, "max_new_tokens": 256})
        except RuntimeError as exc:
            st.info(str(exc))
            return

        col_base, col_ft = st.columns(2)
        with col_base:
            st.subheader("Base Model")
            st.write(result["base"]["answer"])
            st.caption(f"Latency: {result['base']['latency_sec']:.2f} s")

        with col_ft:
            st.subheader("Fine-Tuned Model")
            st.write(result["fine_tuned"]["answer"])
            st.caption(f"Latency: {result['fine_tuned']['latency_sec']:.2f} s")


def main() -> None:
    st.set_page_config(page_title="SLM Fine-Tuning Demo", layout="wide")
    api_url = st.sidebar.text_input("FastAPI backend URL", value=DEFAULT_API_URL)

    render_header()

    try:
        health = api_get(api_url, "/health")
        stats = api_get(api_url, "/pipeline/stats")
    except requests.RequestException:
        st.error(f"FastAPI backend is not reachable at {api_url}. Start it with: {UVICORN_CMD}")
        return

    st.sidebar.caption(
        f"Backend: {health['status']} | Device: {health['device']} | Adapter loaded: {health['adapter_loaded']}"
    )

    tab_pipeline, tab_eval, tab_infer = st.tabs(
        ["Pipeline & Dataset", "Evaluation Benchmark", "Live Inference"]
    )
    with tab_pipeline:
        render_pipeline_tab(api_url, stats)
    with tab_eval:
        render_benchmark_tab(api_url)
    with tab_infer:
        render_inference_tab(api_url, health, stats)


if __name__ == "__main__":
    main()
