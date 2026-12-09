import requests
import streamlit as st

DEFAULT_API_URL = "http://127.0.0.1:8000"
UVICORN_CMD = ".\\.venv\\Scripts\\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000"

STAGE_OPTIONS = {
    "Document Chunks": "chunks",
    "Generated QA Pairs": "raw_qa",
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
        raise RuntimeError(resp.json().get("detail", "Model is not loaded on the backend."))
    resp.raise_for_status()
    return resp.json()


def format_metric_rows(rows: list[dict] | None) -> list[dict[str, str]]:
    if not rows:
        return []
    return [
        {
            "Metric": str(r["metric"]),
            "Base Model": str(r["base_model"]),
            "Fine-Tuned Model": str(r["fine_tuned_model"]),
            "Delta": str(r["delta"]),
        }
        for r in rows
    ]


def show_three_way(gt: str, base_ans: str, ft_ans: str) -> None:
    c1, c2, c3 = st.columns(3)
    for col, title, text in ((c1, "Ground Truth", gt), (c2, "Base Model", base_ans), (c3, "Fine-Tuned Model", ft_ans)):
        with col:
            st.subheader(title)
            st.write(text)


def render_turn_response(turn: dict) -> None:
    base_res, ft_res = turn.get("base"), turn.get("fine_tuned")

    if base_res and ft_res:
        col_base, col_ft = st.columns(2)
        with col_base:
            st.subheader("Base Model")
            st.write(base_res["answer"])
            st.caption(f"Words: {base_res['word_count']}")
        with col_ft:
            st.subheader("Fine-Tuned Model")
            st.write(ft_res["answer"])
            st.caption(f"Words: {ft_res['word_count']}")
    elif base_res:
        st.subheader("Base Model")
        st.write(base_res["answer"])
        st.caption(f"Words: {base_res['word_count']}")
    elif ft_res:
        st.write(ft_res["answer"])
        st.caption(f"Words: {ft_res['word_count']}")

    if base_res and ft_res and turn.get("judge_reason"):
        winner_map = {"fine_tuned": "Fine-Tuned Model", "base": "Base Model", "tie": "Tie"}
        w_raw = str(turn.get("judge_winner") or "").lower()
        st.info(f"Judge Winner: {winner_map.get(w_raw, w_raw or '-')} | Reason: {turn['judge_reason']}")

    if turn.get("reference_answer"):
        with st.expander("Ground Truth Reference", expanded=True):
            st.write(turn["reference_answer"])

    rows = format_metric_rows(turn.get("metrics"))
    if rows:
        st.table(rows)


def render_chatbot_tab(api_url: str, health: dict, eval_files_found: bool) -> None:
    if "chat_turns" not in st.session_state:
        st.session_state.chat_turns = []

    base_loaded = bool(health.get("base_loaded"))
    ft_ready = bool(health.get("finetuned_loaded") or health.get("adapter_loaded"))
    mode_options = ["Base Model Only", "Compare (Base vs. Fine-Tuned)", "Fine-Tuned Assistant Only"]
    mode_label = st.sidebar.radio("Chat response mode", options=mode_options, index=0 if (not ft_ready or not eval_files_found) else 1)

    if st.sidebar.button("Clear chat history"):
        st.session_state.chat_turns = []
        st.rerun()

    if not base_loaded:
        st.warning("Base model is not loaded on the FastAPI backend.")
    elif not ft_ready:
        st.info("Fine-tuned weights not found yet — running with Base Model Only.")

    mode = {"Base Model Only": "base", "Compare (Base vs. Fine-Tuned)": "compare", "Fine-Tuned Assistant Only": "fine_tuned"}[mode_label]
    can_chat = base_loaded and (mode == "base" or ft_ready)

    user_prompt = st.chat_input("Ask a question about domain standards, equipment, or mitigation...", disabled=not can_chat)

    for turn in st.session_state.chat_turns:
        with st.chat_message("user"):
            st.write(turn["question"])
        with st.chat_message("assistant"):
            render_turn_response(turn)

    if user_prompt and can_chat:
        with st.chat_message("user"):
            st.write(user_prompt)

        history = []
        for t in st.session_state.chat_turns[-4:]:
            history.append({"role": "user", "content": t["question"]})
            ans = (t["fine_tuned"]["answer"] if (mode != "base" and t.get("fine_tuned")) else (t["base"]["answer"] if t.get("base") else ""))
            if ans:
                history.append({"role": "assistant", "content": ans})
        history.append({"role": "user", "content": user_prompt})

        try:
            with st.chat_message("assistant"):
                with st.spinner("Generating response via FastAPI..."):
                    res = api_post(api_url, "/chat", {"messages": history, "mode": mode, "max_new_tokens": 256})
                turn = {
                    "question": res["question"],
                    "base": res.get("base"),
                    "fine_tuned": res.get("fine_tuned"),
                    "reference_answer": res.get("reference_answer"),
                    "metrics": res.get("metrics"),
                    "judge_winner": res.get("judge_winner"),
                    "judge_reason": res.get("judge_reason"),
                }
                render_turn_response(turn)
            st.session_state.chat_turns.append(turn)
        except RuntimeError as exc:
            st.info(str(exc))


def render_metrics_tab(api_url: str, bench: dict) -> None:
    judges = ", ".join(bench.get("judge_models") or []) or "Separate LLM Judge"
    st.caption(
        f"Base Qwen3-0.6B vs. Fine-Tuned scored by Judge LLM ({judges}) across {bench['total_samples']} questions."
        if bench.get("judge_used")
        else "Base Qwen3-0.6B vs. Fine-Tuned evaluation metrics and training loss curves."
    )

    if not bench["eval_files_found"]:
        st.info("Evaluation files (llm_judge_report.json / base_answers_100.json / finetuned_answers_100.json) not found in data/eval/.")

    cards = bench["metrics"][:5]
    for col, row in zip(st.columns(len(cards)), cards):
        col.metric(f"Fine-Tuned {row['metric']}", row["fine_tuned_model"], delta=None if row["delta"] == "Not recorded" else f"{row['delta']} vs Base")

    st.table(format_metric_rows(bench["metrics"]))

    if bench.get("training_history"):
        st.subheader("Training & Validation Loss")
        chart_rows = [
            {"step": item.get("step", idx), **({"train_loss": item["loss"]} if "loss" in item else {}), **({"val_loss": item["eval_loss"]} if "eval_loss" in item else {})}
            for idx, item in enumerate(bench["training_history"])
            if "loss" in item or "eval_loss" in item
        ]
        if chart_rows:
            st.line_chart(chart_rows, x="step")
    else:
        st.info("No training_history.json found in data/eval/ yet.")

    if bench["eval_files_found"] and bench["total_samples"] > 0:
        idx = int(st.number_input(f"Evaluation sample index (0 to {bench['total_samples'] - 1})", min_value=0, max_value=bench["total_samples"] - 1, value=0, step=1))
        sample = api_get(api_url, "/benchmark", params={"index": idx})["sample"]
        st.write(f"Question: {sample['question']}")
        show_three_way(sample["ground_truth"], sample["base_answer"], sample["fine_tuned_answer"])
        if sample.get("judge_reason"):
            st.info(f"Judge Winner: {sample.get('judge_winner', '-')} | Reason: {sample['judge_reason']}")
        if sample.get("sample_metrics"):
            st.caption("Per-question metrics (Base vs. Fine-Tuned)")
            st.table(format_metric_rows(sample["sample_metrics"]))


def render_error_and_dataset_tab(api_url: str, stats: dict, bench: dict) -> None:
    st.caption("Error analysis on evaluation predictions, LLM judge verdict summary, and dataset pipeline statistics.")

    win_counts = bench.get("win_counts")
    if win_counts:
        st.subheader("LLM Judge Head-to-Head Verdict")
        cols = st.columns(3)
        cols[0].metric("Fine-Tuned Won", str(win_counts.get("fine_tuned", 0)))
        cols[1].metric("Tie", str(win_counts.get("tie", 0)))
        cols[2].metric("Base Won", str(win_counts.get("base", 0)))

    st.subheader("Error Analysis")
    ea = bench.get("error_analysis")
    if ea:
        st.table([{"Category": r["category"], "Count": str(r["count"]), "Share": str(r["share_pct"])} for r in ea["categories"]])
        lowest = ea.get("lowest_examples", [])
        if lowest:
            err_idx = int(st.number_input(f"Inspect low-scoring example (0 to {len(lowest) - 1})", min_value=0, max_value=len(lowest) - 1, value=0, step=1))
            item = lowest[err_idx]
            st.caption(
                f"Index: {item['index']} | Category: {item['category']} | ROUGE-L: {item['rougeL']:.4f} | Relevance: {item['relevance_score']:.2f}/5.0"
                + (f" | Overall: {item['overall_score']:.2f}/10 | Winner: {item.get('judge_winner', '-')}" if item.get("overall_score") is not None else "")
            )
            st.write(f"Question: {item['question']}")
            if item.get("judge_reason"):
                st.info(f"Judge Reason: {item['judge_reason']}")
            show_three_way(item["ground_truth"], item["base_answer"], item["fine_tuned_answer"])
    else:
        st.info("Evaluation breakdown will populate once llm_judge_report.json or eval outputs are in data/eval/.")

    st.subheader("Dataset Overview")
    cols = st.columns(3)
    cols[0].metric("Document chunks", f"{stats['chunks']:,}")
    cols[1].metric("Unique QA pairs", f"{stats['raw_qa']:,}")
    cols[2].metric("Final splits (train/val/test)", f"{stats['train']} / {stats['val']} / {stats['test']}")

    st.table([
        {"Stage": "1. PDF Chunking", "Records": f"{stats['chunks']:,}", "Notes": "PyMuPDF 450-word chunks (75-word overlap)"},
        {"Stage": "2. Multi-Endpoint QA Gen", "Records": f"{stats['raw_qa']:,}", "Notes": "15-pass synthetic QA generation (inline deduplication)"},
        {"Stage": "3. Final Splits (80/10/10)", "Records": f"{stats['train']} / {stats['val']} / {stats['test']}", "Notes": "Qwen3 chat-formatted train/val/test splits"},
    ])

    stage_label = st.selectbox("Inspect pipeline stage", list(STAGE_OPTIONS.keys()))
    stage_key = STAGE_OPTIONS[stage_label]
    total = stats["stages"].get(stage_key, {}).get("count", 0)
    if total == 0:
        st.info(f"No records available for stage '{stage_label}'.")
        return

    row_idx = int(st.number_input(f"Row index (0 to {total - 1})", min_value=0, max_value=total - 1, value=0, step=1))
    record = api_get(api_url, "/pipeline/sample", params={"stage": stage_key, "index": row_idx})["record"]
    if "messages" in record:
        q = next((m.get("content", "") for m in record["messages"] if m.get("role") == "user"), "")
        a = next((m.get("content", "") for m in record["messages"] if m.get("role") == "assistant"), "")
        c1, c2 = st.columns(2)
        c1.subheader("Question")
        c1.write(q)
        c2.subheader("Target Answer")
        c2.write(a)
    elif "question" in record and "answer" in record:
        c1, c2 = st.columns(2)
        c1.subheader("Question")
        c1.write(record["question"])
        c2.subheader("Answer")
        c2.write(record["answer"])
    st.caption("Raw JSON record")
    st.json(record)


def main() -> None:
    st.set_page_config(page_title="Domain-Specific SLM Fine-Tuning", layout="wide")
    api_url = st.sidebar.text_input("FastAPI backend URL", value=DEFAULT_API_URL)

    st.title("Domain-Specific SLM Fine-Tuning")
    st.caption("Model: Qwen/Qwen3-0.6B (~600M params) | Method: Unquantized LoRA SFT (r=16, alpha=32, lr=1e-4)")

    try:
        health = api_get(api_url, "/health")
        stats = api_get(api_url, "/pipeline/stats")
        bench = api_get(api_url, "/benchmark", params={"index": 0})
    except requests.RequestException:
        st.error(f"FastAPI backend is not reachable at {api_url}. Start it with: {UVICORN_CMD}")
        return

    ft_flag = bool(health.get("finetuned_loaded") or health.get("adapter_loaded"))
    st.sidebar.caption(
        f"Backend: {health['status']} | Device: {health['device']} | Base: {health.get('base_loaded', False)} | Fine-Tuned: {ft_flag} ({health.get('model_mode', 'base_only')})"
    )

    tab_chat, tab_metrics, tab_analysis = st.tabs(["Chatbot", "Metrics & Loss Curves", "Evaluation & Dataset Overview"])
    with tab_chat:
        render_chatbot_tab(api_url, health, bool(bench.get("eval_files_found")))
    with tab_metrics:
        render_metrics_tab(api_url, bench)
    with tab_analysis:
        render_error_and_dataset_tab(api_url, stats, bench)


if __name__ == "__main__":
    main()
