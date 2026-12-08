import requests
import streamlit as st

DEFAULT_API_URL = "http://127.0.0.1:8000"
UVICORN_CMD = ".\\.venv\\Scripts\\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000"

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
        detail = resp.json().get("detail", "Model is not loaded on the backend.")
        raise RuntimeError(detail)
    resp.raise_for_status()
    return resp.json()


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
    st.title("Domain-Specific SLM Fine-Tuning")
    st.caption(
        "Model: Qwen/Qwen3-0.6B (~600M params) | Method: Unquantized LoRA SFT (r=16, alpha=32, lr=1e-4)"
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


def render_chatbot_tab(api_url: str, health: dict, eval_files_found: bool) -> None:
    if "chat_turns" not in st.session_state:
        st.session_state.chat_turns = []

    base_loaded = bool(health.get("base_loaded"))
    ft_ready = bool(health.get("finetuned_loaded") or health.get("adapter_loaded"))
    mode_options = [
        "Base Model Only",
        "Compare (Base vs. Fine-Tuned)",
        "Fine-Tuned Assistant Only",
    ]
    default_idx = 0 if (not ft_ready or not eval_files_found) else 1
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
    can_chat = (
        base_loaded
        if mode == "base"
        else (base_loaded and ft_ready if mode == "compare" else ft_ready)
    )

    if st.sidebar.button("Clear chat history"):
        st.session_state.chat_turns = []
        st.rerun()

    top_prompt_box = st.container()
    history_box = st.container()

    with top_prompt_box:
        user_prompt = st.chat_input("Ask a question...", disabled=not can_chat)
        if mode == "base" and not base_loaded:
            reason = health.get("load_reason")
            msg = f"Base model (Qwen/Qwen3-0.6B) is not loaded on the backend: {reason}" if reason else "Base model (Qwen/Qwen3-0.6B) is not loaded on the backend."
            st.warning(msg)
        elif mode != "base" and not ft_ready:
            expected = health.get("finetuned_path") or health.get("adapter_path", "models/qwen3-0.6b-finetuned")
            st.info(
                f"Fine-tuned model is not loaded on backend (expected path: {expected}). "
                "Select 'Base Model Only' to test the pure base model."
            )

    with history_box:
        for turn in st.session_state.chat_turns:
            with st.chat_message("user"):
                st.write(turn["question"])
            with st.chat_message("assistant"):
                render_turn_response(turn)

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
    if bench.get("judge_used"):
        judges = ", ".join(bench.get("judge_models") or []) or "Separate LLM Judge"
        st.caption(
            f"Base Qwen3-0.6B vs. Fine-Tuned evaluation scored by Judge LLM ({judges}) across {bench['total_samples']} questions."
        )
    else:
        st.caption("Base Qwen3-0.6B vs. Fine-Tuned evaluation metrics and training loss curves.")

    if not bench["eval_files_found"]:
        st.info(
            "Evaluation artifacts (llm_judge_report.json / base_answers_100.json / finetuned_answers_100.json) "
            "are not present yet in data/eval/."
        )

    card_rows = bench["metrics"][:5]
    metric_cols = st.columns(len(card_rows))
    for col, row in zip(metric_cols, card_rows):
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
                f"Evaluation sample index (0 to {bench['total_samples'] - 1})",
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

        if sample.get("judge_reason"):
            st.info(
                f"Judge Winner: {sample.get('judge_winner', '-')} | Reason: {sample['judge_reason']}"
            )

        if sample.get("sample_metrics"):
            st.caption("Per-question metrics (Base vs. Fine-Tuned)")
            st.table(format_metric_rows(sample["sample_metrics"]))


def render_error_and_dataset_tab(api_url: str, stats: dict, bench: dict) -> None:
    st.caption("Error analysis on evaluation predictions, LLM judge verdict summary, and dataset pipeline statistics.")

    win_counts = bench.get("win_counts")
    if win_counts:
        st.subheader("LLM Judge Head-to-Head Verdict")
        w_cols = st.columns(3)
        w_cols[0].metric("Fine-Tuned Won", str(win_counts.get("fine_tuned", 0)))
        w_cols[1].metric("Tie", str(win_counts.get("tie", 0)))
        w_cols[2].metric("Base Won", str(win_counts.get("base", 0)))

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
            if item.get("overall_score") is not None:
                st.caption(
                    f"Index: {item['index']} | Category: {item['category']} | "
                    f"ROUGE-L: {item['rougeL']:.4f} | Relevance: {item['relevance_score']:.2f}/5.0 | "
                    f"Overall: {item['overall_score']:.2f}/10 | Winner: {item.get('judge_winner', '-')}"
                )
            else:
                st.caption(
                    f"Test Index: {item['index']} | Category: {item['category']} | "
                    f"ROUGE-L: {item['rougeL']:.4f} | Relevance: {item['relevance_score']:.2f}/5.0"
                )
            st.write(f"Question: {item['question']}")
            if item.get("judge_reason"):
                st.info(f"Judge Reason: {item['judge_reason']}")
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
        st.info("Evaluation breakdown will populate once llm_judge_report.json or eval outputs are in data/eval/.")

    st.subheader("Dataset Overview")
    cols = st.columns(4)
    cols[0].metric("Document chunks", f"{stats['chunks']:,}")
    cols[1].metric("Raw QA pairs", f"{stats['raw_qa']:,}")
    cols[2].metric("Curated QA pairs", f"{stats['curated_qa']:,}")
    cols[3].metric(
        "Final splits (train/val/test)",
        f"{stats['train']} / {stats['val']} / {stats['test']}",
    )

    funnel_rows = [
        {"Stage": "1. PDF Chunking", "Records": f"{stats['chunks']:,}", "Notes": "PyMuPDF 450-word chunks (75-word overlap)"},
        {"Stage": "2. Multi-Endpoint QA Gen", "Records": f"{stats['raw_qa']:,}", "Notes": "15-pass synthetic QA generation across endpoint pool"},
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

    ft_flag = bool(health.get("finetuned_loaded") or health.get("adapter_loaded"))
    mode_tag = health.get("model_mode", "base_only")
    st.sidebar.caption(
        f"Backend: {health['status']} | Device: {health['device']} | Base: {health.get('base_loaded', False)} | Fine-Tuned: {ft_flag} ({mode_tag})"
    )

    tab_chat, tab_metrics, tab_analysis = st.tabs(
        ["Chatbot", "Metrics & Loss Curves", "Evaluation & Dataset Overview"]
    )
    with tab_chat:
        render_chatbot_tab(api_url, health, bool(bench.get("eval_files_found")))
    with tab_metrics:
        render_metrics_tab(api_url, bench)
    with tab_analysis:
        render_error_and_dataset_tab(api_url, stats, bench)


if __name__ == "__main__":
    main()
