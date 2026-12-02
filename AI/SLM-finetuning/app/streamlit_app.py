import random

import requests
import streamlit as st

DEFAULT_API_URL = "http://127.0.0.1:8000"
UVICORN_CMD = ".\\.venv\\Scripts\\uvicorn.exe backend.main:app --host 127.0.0.1 --port 8000"

STAGE_OPTIONS = {
    "OGMP Chunks": "chunks",
    "Raw QA": "raw_qa",
    "Curated QA": "curated_qa",
    "Final Train Split": "train",
    "Final Test Split": "test",
}


def api_get(base_url: str, path: str, params: dict | None = None, timeout: float = 10.0) -> dict:
    resp = requests.get(f"{base_url.rstrip('/')}{path}", params=params, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def api_post(base_url: str, path: str, payload: dict, timeout: float = 180.0) -> dict:
    resp = requests.post(f"{base_url.rstrip('/')}{path}", json=payload, timeout=timeout)
    if resp.status_code == 503:
        detail = resp.json().get("detail", "Model adapter is not loaded on the backend.")
        raise RuntimeError(detail)
    resp.raise_for_status()
    return resp.json()


@st.cache_data(ttl=60)
def fetch_test_samples(base_url: str, test_count: int, seed: int = 42) -> list[dict[str, str]]:
    limit = min(test_count, 15)
    if limit <= 0:
        return []
    indices = (
        sorted(random.Random(seed).sample(range(test_count), limit))
        if test_count > limit
        else list(range(test_count))
    )
    samples: list[dict[str, str]] = []
    for idx in indices:
        data = api_get(base_url, "/pipeline/sample", params={"stage": "test", "index": idx})
        msgs = data.get("record", {}).get("messages", [])
        user_msg = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
        asst_msg = next((m.get("content", "") for m in msgs if m.get("role") == "assistant"), "")
        if user_msg:
            samples.append({"index": str(idx), "question": user_msg, "reference_answer": asst_msg})
    return samples


def format_metric_rows(rows: list[dict]) -> list[dict[str, str]]:
    return [
        {
            "Metric": str(row["metric"]),
            "Base Model": str(row["base_model"]),
            "Fine-Tuned Model": str(row["fine_tuned_model"]),
            "Delta": str(row["delta"]),
        }
        for row in rows
    ]


def build_turn_metrics(
    base_res: dict | None, ft_res: dict | None, extra_metrics: list[dict] | None
) -> list[dict[str, str]]:
    rows = [
        {
            "Metric": "Latency (s)",
            "Base Model": f"{base_res['latency_sec']:.2f}" if base_res is not None else "-",
            "Fine-Tuned Model": f"{ft_res['latency_sec']:.2f}" if ft_res is not None else "-",
            "Delta": (
                f"{ft_res['latency_sec'] - base_res['latency_sec']:+.2f}"
                if (base_res is not None and ft_res is not None)
                else "-"
            ),
        },
        {
            "Metric": "Response Length (words)",
            "Base Model": str(base_res["word_count"]) if base_res is not None else "-",
            "Fine-Tuned Model": str(ft_res["word_count"]) if ft_res is not None else "-",
            "Delta": (
                f"{ft_res['word_count'] - base_res['word_count']:+d}"
                if (base_res is not None and ft_res is not None)
                else "-"
            ),
        },
    ]
    if extra_metrics:
        rows.extend(format_metric_rows(extra_metrics))
    return rows


def render_header() -> None:
    st.title("SLM Fine-Tuning")
    st.caption(
        "Model: Qwen/Qwen3-0.6B (~600M params) | Method: QLoRA SFT (r=32, alpha=64, lr=1e-4) | Domain: OGMP 2.0 Methane Guidance"
    )
    st.code(
        "Track A (OGMP Data): OGMP PDFs -> PyMuPDF 450w/75w Chunks -> 4-Pass Multi-Endpoint QA Gen -> Normalized Dedup -> 80/10/10 Splits\n"
        "Track B (SLM Training): Base Eval -> QLoRA SFT -> Fine-Tuned Eval (BLEU, ROUGE-L, Relevance, Error Analysis) -> Chatbot UI",
        language="text",
    )


def render_turn_response(turn: dict) -> None:
    base_res = turn.get("base")
    ft_res = turn.get("fine_tuned")

    if base_res is not None and ft_res is not None:
        col_base, col_ft = st.columns(2)
        with col_base:
            st.subheader("Base Model")
            st.write(base_res["answer"])
            st.caption(f"Latency: {base_res['latency_sec']:.2f} s | Words: {base_res['word_count']}")
        with col_ft:
            st.subheader("Fine-Tuned Model")
            st.write(ft_res["answer"])
            st.caption(f"Latency: {ft_res['latency_sec']:.2f} s | Words: {ft_res['word_count']}")
    elif base_res is not None:
        st.subheader("Base Model")
        st.write(base_res["answer"])
        st.caption(f"Latency: {base_res['latency_sec']:.2f} s | Words: {base_res['word_count']}")
    elif ft_res is not None:
        st.write(ft_res["answer"])
        st.caption(f"Latency: {ft_res['latency_sec']:.2f} s | Words: {ft_res['word_count']}")

    if turn.get("reference_answer"):
        with st.expander("Ground Truth Reference", expanded=True):
            st.write(turn["reference_answer"])

    st.table(build_turn_metrics(base_res, ft_res, turn.get("metrics")))


def render_chatbot_tab(api_url: str, health: dict, stats: dict, eval_files_found: bool) -> None:
    st.caption(
        "Multi-turn OGMP 2.0 chatbot via FastAPI. Use Base Model Only to test pure Qwen3-0.6B against your QA pairs before fine-tuning."
    )

    if "chat_turns" not in st.session_state:
        st.session_state.chat_turns = []
    if "sample_seed" not in st.session_state:
        st.session_state.sample_seed = 42

    base_loaded = bool(health.get("base_loaded"))
    adapter_loaded = bool(health.get("adapter_loaded"))
    mode_options = [
        "Base Model Only",
        "Compare (Base vs. Fine-Tuned)",
        "Fine-Tuned Assistant Only",
    ]
    default_idx = 0 if (not adapter_loaded or not eval_files_found) else 1
    mode_label = st.sidebar.radio(
        "Chat response mode",
        mode_options,
        index=default_idx,
    )
    mode_map = {
        "Base Model Only": "base",
        "Compare (Base vs. Fine-Tuned)": "compare",
        "Fine-Tuned Assistant Only": "fine_tuned",
    }
    mode = mode_map[mode_label]
    can_chat = base_loaded if mode == "base" else adapter_loaded

    if st.sidebar.button("Clear chat history"):
        st.session_state.chat_turns = []
        st.rerun()

    test_samples = fetch_test_samples(api_url, stats["test"], st.session_state.sample_seed)
    ref_by_question = {item["question"]: item["reference_answer"] for item in test_samples}

    if test_samples:
        sample_col, btn_col, shuffle_col = st.columns([4, 1, 1])
        with sample_col:
            picked = st.selectbox(
                "Random test question (from data/final/test.jsonl)",
                [item["question"] for item in test_samples],
            )
        with btn_col:
            st.write("")
            st.write("")
            send_sample = st.button("Ask sample", disabled=not can_chat)
        with shuffle_col:
            st.write("")
            st.write("")
            if st.button("Shuffle QA"):
                st.session_state.sample_seed += 1
                st.rerun()
    else:
        picked = ""
        send_sample = False

    if mode == "base" and not base_loaded:
        reason = health.get("load_reason")
        if reason:
            st.warning(f"Base model (Qwen/Qwen3-0.6B) is not loaded on the backend: {reason}")
        elif adapter_loaded and "base_loaded" not in health:
            st.warning(
                "An older backend instance is still running on port 8000 (missing 'base_loaded' in /health). "
                "Restart uvicorn to load the updated backend."
            )
        else:
            st.warning("Base model (Qwen/Qwen3-0.6B) is not loaded on the backend.")
    elif mode != "base" and not adapter_loaded:
        st.info(
            f"Adapter is not loaded on backend (expected path: {health.get('adapter_path', 'models/qwen3-0.6b-lora')}). "
            "Select 'Base Model Only' to test the pure base model."
        )
    elif mode == "base" and adapter_loaded and not eval_files_found:
        st.info(
            "Defaulted to 'Base Model Only' (disabling any attached adapter) because no new evaluation artifacts were found in data/eval/ yet."
        )

    for turn in st.session_state.chat_turns:
        with st.chat_message("user"):
            st.write(turn["question"])
        with st.chat_message("assistant"):
            render_turn_response(turn)

    typed_prompt = st.chat_input("Ask an OGMP methane engineering question...", disabled=not can_chat)
    user_prompt = typed_prompt or (picked if send_sample else None)

    if user_prompt and can_chat:
        with st.chat_message("user"):
            st.write(user_prompt)

        history_payload: list[dict[str, str]] = []
        for turn in st.session_state.chat_turns[-4:]:
            asst_ans = (
                turn["fine_tuned"]["answer"]
                if (mode != "base" and turn.get("fine_tuned") is not None)
                else (
                    turn["base"]["answer"]
                    if turn.get("base") is not None
                    else (turn["fine_tuned"]["answer"] if turn.get("fine_tuned") is not None else "")
                )
            )
            history_payload.append({"role": "user", "content": turn["question"]})
            if asst_ans:
                history_payload.append({"role": "assistant", "content": asst_ans})
        history_payload.append({"role": "user", "content": user_prompt})

        payload = {
            "messages": history_payload,
            "mode": mode,
            "max_new_tokens": 256,
            "reference_answer": ref_by_question.get(user_prompt.strip()),
        }
        try:
            with st.chat_message("assistant"):
                with st.spinner("Generating response via FastAPI..."):
                    res = api_post(api_url, "/chat", payload)
                turn_record = {
                    "question": res["question"],
                    "base": res.get("base"),
                    "fine_tuned": res.get("fine_tuned"),
                    "reference_answer": res.get("reference_answer"),
                    "metrics": res.get("metrics"),
                }
                render_turn_response(turn_record)
            st.session_state.chat_turns.append(turn_record)
        except RuntimeError as exc:
            st.info(str(exc))


def render_metrics_tab(api_url: str, bench: dict) -> None:
    st.caption("Base Qwen3-0.6B vs. QLoRA fine-tuned evaluation metrics and training loss curves.")

    if not bench["eval_files_found"]:
        st.info(
            "Evaluation artifacts (baseline_outputs.jsonl / finetuned_outputs.jsonl) are not present yet in data/eval/. "
            "Run Colab training & export artifacts into data/eval/."
        )

    metric_cols = st.columns(len(bench["metrics"]))
    for col, row in zip(metric_cols, bench["metrics"]):
        col.metric(
            f"Fine-Tuned {row['metric']}",
            row["fine_tuned_model"],
            delta=None if row["delta"] == "Not recorded" else f"{row['delta']} vs Base",
        )

    st.table(format_metric_rows(bench["metrics"]))

    if bench.get("training_history"):
        st.subheader("Training & Validation Loss")
        chart_rows = [
            {
                "step": item.get("step", idx),
                **({"train_loss": item["loss"]} if "loss" in item else {}),
                **({"val_loss": item["eval_loss"]} if "eval_loss" in item else {}),
            }
            for idx, item in enumerate(bench["training_history"])
            if "loss" in item or "eval_loss" in item
        ]
        if chart_rows:
            st.line_chart(chart_rows, x="step")
    else:
        st.info("No training_history.json found in data/eval/ yet.")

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

        if sample.get("sample_metrics"):
            st.caption("Per-question metrics (Base vs. Fine-Tuned)")
            st.table(format_metric_rows(sample["sample_metrics"]))


def render_error_and_dataset_tab(api_url: str, stats: dict, bench: dict) -> None:
    st.caption("Error analysis on held-out test predictions and OGMP dataset pipeline statistics.")

    st.subheader("Error Analysis")
    error_analysis = bench.get("error_analysis")
    if error_analysis:
        cat_rows = [
            {
                "Category": row["category"],
                "Count": str(row["count"]),
                "Share": str(row["share_pct"]),
            }
            for row in error_analysis["categories"]
        ]
        st.table(cat_rows)

        lowest = error_analysis.get("lowest_examples", [])
        if lowest:
            err_idx = int(
                st.number_input(
                    f"Inspect low-scoring example (0 to {len(lowest) - 1})",
                    min_value=0,
                    max_value=len(lowest) - 1,
                    value=0,
                    step=1,
                )
            )
            item = lowest[err_idx]
            st.caption(
                f"Test Index: {item['index']} | Category: {item['category']} | "
                f"ROUGE-L: {item['rougeL']:.4f} | Relevance: {item['relevance_score']:.2f}/5.0"
            )
            st.write(f"Question: {item['question']}")
            c1, c2, c3 = st.columns(3)
            with c1:
                st.subheader("Ground Truth")
                st.write(item["ground_truth"])
            with c2:
                st.subheader("Base Model")
                st.write(item["base_answer"])
            with c3:
                st.subheader("Fine-Tuned Model")
                st.write(item["fine_tuned_answer"])
    else:
        st.info("Error analysis will populate once eval_report.json or evaluation outputs are placed in data/eval/.")

    st.subheader("OGMP Dataset Overview")
    cols = st.columns(4)
    cols[0].metric("OGMP chunks", f"{stats['chunks']:,}")
    cols[1].metric("Raw QA pairs", f"{stats['raw_qa']:,}")
    cols[2].metric("Curated QA pairs", f"{stats['curated_qa']:,}")
    cols[3].metric(
        "Final splits (train/val/test)",
        f"{stats['train']} / {stats['val']} / {stats['test']}",
    )

    funnel_rows = [
        {"Stage": "1. OGMP PDF Chunking", "Records": f"{stats['chunks']:,}", "Notes": "PyMuPDF 450-word chunks (75-word overlap)"},
        {"Stage": "2. Multi-Endpoint QA Gen", "Records": f"{stats['raw_qa']:,}", "Notes": "4-pass synthetic QA generation across endpoint pool"},
        {"Stage": "3. Normalized Deduplication", "Records": f"{stats['curated_qa']:,}", "Notes": "Deterministic deduplication (no BGE/FAISS)"},
        {"Stage": "4. Final Splits (80/10/10)", "Records": f"{stats['train']} / {stats['val']} / {stats['test']}", "Notes": "Qwen3 chat-formatted train/val/test splits"},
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


def main() -> None:
    st.set_page_config(page_title="OGMP SLM Fine-Tuning Chatbot", layout="wide")
    api_url = st.sidebar.text_input("FastAPI backend URL", value=DEFAULT_API_URL)

    render_header()

    try:
        health = api_get(api_url, "/health")
        stats = api_get(api_url, "/pipeline/stats")
        bench = api_get(api_url, "/benchmark", params={"index": 0})
    except requests.RequestException:
        st.error(f"FastAPI backend is not reachable at {api_url}. Start it with: {UVICORN_CMD}")
        return

    st.sidebar.caption(
        f"Backend: {health['status']} | Device: {health['device']} | Base: {health.get('base_loaded', False)} | Adapter: {health['adapter_loaded']}"
    )

    tab_chat, tab_metrics, tab_analysis = st.tabs(
        ["OGMP Chatbot", "Metrics & Loss Curves", "Error Analysis & Dataset Overview"]
    )
    with tab_chat:
        render_chatbot_tab(api_url, health, stats, bool(bench.get("eval_files_found")))
    with tab_metrics:
        render_metrics_tab(api_url, bench)
    with tab_analysis:
        render_error_and_dataset_tab(api_url, stats, bench)


if __name__ == "__main__":
    main()
