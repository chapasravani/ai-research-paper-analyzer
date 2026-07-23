"""
streamlit_app.py
================
Modern, dark-themed Streamlit UI for the AI-Powered Research Paper Analyzer.

Run with:
    streamlit run streamlit_app.py
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import streamlit as st

from pdf_reader import PDFReadError, extract_text_from_pdf
from state import MAX_RETRIES, ResearchState
from utils import get_logger, get_settings, render_markdown_report
from workflow import build_graph

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Page config & theming
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Research Paper Analyzer",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    :root {
        --bg-primary: #0e1117;
        --bg-secondary: #161b22;
        --accent: #7c5cff;
        --accent-2: #22d3ee;
        --text-primary: #e6edf3;
        --text-muted: #8b949e;
    }
    .stApp {
        background: radial-gradient(circle at top left, #14182b 0%, #0e1117 55%);
        color: var(--text-primary);
    }
    section[data-testid="stSidebar"] {
        background-color: var(--bg-secondary);
        border-right: 1px solid #2a2f3a;
    }
    h1, h2, h3 {
        font-weight: 700 !important;
        letter-spacing: -0.02em;
    }
    .hero-title {
        background: linear-gradient(90deg, var(--accent), var(--accent-2));
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.4rem;
        font-weight: 800;
        margin-bottom: 0;
    }
    .hero-subtitle {
        color: var(--text-muted);
        font-size: 1.05rem;
        margin-top: 0.2rem;
    }
    .metric-card {
        background: var(--bg-secondary);
        border: 1px solid #2a2f3a;
        border-radius: 12px;
        padding: 1rem 1.25rem;
    }
    .agent-status {
        display: flex;
        align-items: center;
        gap: 0.6rem;
        padding: 0.55rem 0.9rem;
        border-radius: 8px;
        background: var(--bg-secondary);
        border: 1px solid #2a2f3a;
        margin-bottom: 0.4rem;
        font-size: 0.92rem;
    }
    .badge {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 700;
    }
    .badge-pass { background: rgba(34,197,94,0.15); color: #22c55e; }
    .badge-retry { background: rgba(234,179,8,0.15); color: #eab308; }
    .badge-pending { background: rgba(139,148,158,0.15); color: #8b949e; }
    .stButton>button {
        background: linear-gradient(90deg, var(--accent), var(--accent-2));
        color: #0e1117;
        font-weight: 700;
        border: none;
        border-radius: 8px;
        padding: 0.55rem 1.4rem;
    }
    div[data-testid="stExpander"] {
        background: var(--bg-secondary);
        border: 1px solid #2a2f3a;
        border-radius: 10px;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PIPELINE_STAGES = [
    ("boss_init", "Boss Agent — Extracting Metadata"),
    ("analyze_paper", "Paper Analyzer Agent"),
    ("review_analysis", "Review Agent — Analysis"),
    ("generate_summary", "Summary Agent"),
    ("review_summary", "Review Agent — Summary"),
    ("extract_citations", "Citation Agent"),
    ("review_citations", "Review Agent — Citations"),
    ("generate_insights", "Key Insight Agent"),
    ("review_insights", "Review Agent — Insights"),
    ("boss_finalize", "Boss Agent — Assembling Final Brief"),
]


def render_header() -> None:
    st.markdown('<p class="hero-title">📄 AI-Powered Research Paper Analyzer</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="hero-subtitle">Multi-agent LangGraph pipeline: analyze, review, and '
        "summarize academic papers into a polished research brief.</p>",
        unsafe_allow_html=True,
    )
    st.write("")


def render_sidebar() -> None:
    settings = get_settings()
    with st.sidebar:
        st.markdown("### ⚙️ Pipeline Configuration")
        st.markdown(
            f"- **Model:** `{settings.openai_model}`\n"
            f"- **Temperature:** `{settings.openai_temperature}`\n"
            f"- **Max review-triggered retries:** `{MAX_RETRIES}`\n"
            f"- **Max transient-failure attempts:** `{settings.llm_max_attempts}`\n"
            "- **Review threshold:** `score ≥ 7`"
        )
        st.markdown("---")
        st.markdown("### 🧭 Agent Graph")
        st.markdown(
            "Boss → Analyzer → Review → *(retry?)* → Summary → Review → "
            "*(retry?)* → Citations → Review → *(retry?)* → Insights → "
            "Review → *(retry?)* → Boss → **Brief**"
        )
        st.markdown("---")
        st.caption("Built with LangGraph · LangChain · GPT-4o-mini · Streamlit")


def run_pipeline_with_progress(pdf_path: str) -> ResearchState:
    """Run the LangGraph pipeline while streaming live progress to the UI."""
    progress_bar = st.progress(0.0, text="Reading PDF...")
    status_container = st.container()
    agent_status_placeholders = {key: status_container.empty() for key, _ in PIPELINE_STAGES}

    for key, label in PIPELINE_STAGES:
        agent_status_placeholders[key].markdown(
            f'<div class="agent-status">⏳ <b>{label}</b> '
            f'<span class="badge badge-pending">PENDING</span></div>',
            unsafe_allow_html=True,
        )

    raw_text = extract_text_from_pdf(pdf_path)
    graph = build_graph()
    initial_state = ResearchState(pdf_path=pdf_path, raw_text=raw_text)

    total_stages = len(PIPELINE_STAGES)
    completed_stages = 0
    last_state_dict: dict = {}
    stage_labels = dict(PIPELINE_STAGES)

    for step_output in graph.stream(
        initial_state, config={"recursion_limit": 50}, stream_mode="updates"
    ):
        for node_name, node_update in step_output.items():
            last_state_dict.update(node_update or {})
            if node_name not in agent_status_placeholders:
                continue

            completed_stages = min(completed_stages + 1, total_stages)
            progress_bar.progress(
                completed_stages / total_stages,
                text=f"Running: {stage_labels.get(node_name, node_name)}",
            )

            badge = "badge-pass"
            extra = ""
            review_key = (
                f"{node_name.replace('review_', '')}_review"
                if node_name.startswith("review_")
                else None
            )
            if review_key and node_update.get(review_key):
                review = node_update[review_key]
                if not review.approved:
                    badge = "badge-retry"
                    extra = f" — score {review.score}/10, regenerating..."
                else:
                    extra = f" — score {review.score}/10 ✓"

            agent_status_placeholders[node_name].markdown(
                f'<div class="agent-status">✅ <b>{stage_labels.get(node_name, node_name)}</b> '
                f'<span class="badge {badge}">DONE</span>{extra}</div>',
                unsafe_allow_html=True,
            )

    progress_bar.progress(1.0, text="Analysis complete!")
    final_state = ResearchState(pdf_path=pdf_path, raw_text=raw_text)
    final_state = final_state.model_copy(update=last_state_dict)
    return final_state


def render_results(state: ResearchState) -> None:
    brief = state.final_brief
    if not brief:
        st.error("Pipeline finished without producing a research brief.")
        if state.errors:
            for err in state.errors:
                st.error(err)
        return

    st.success("Research brief generated successfully!")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f'<div class="metric-card"><b>Title</b><br>{brief.title}</div>', unsafe_allow_html=True)
    with col2:
        authors_str = ", ".join(brief.authors) if brief.authors else "Unknown"
        st.markdown(f'<div class="metric-card"><b>Authors</b><br>{authors_str}</div>', unsafe_allow_html=True)
    with col3:
        st.markdown(
            f'<div class="metric-card"><b>Year</b><br>{brief.publication_year or "Unknown"}</div>',
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(
            f'<div class="metric-card"><b>Avg. Review Score</b><br>{brief.average_review_score}/10</div>',
            unsafe_allow_html=True,
        )

    st.write("")

    with st.expander("🧩 Problem Statement & Methodology", expanded=True):
        st.markdown(f"**Problem Statement**\n\n{brief.problem_statement}")
        st.markdown(f"**Methodology**\n\n{brief.methodology}")

    with st.expander("📊 Dataset, Experiments & Results"):
        st.markdown(f"**Dataset**\n\n{brief.dataset}")
        st.markdown(f"**Experiments**\n\n{brief.experiments}")
        st.markdown(f"**Results**\n\n{brief.results}")
        st.markdown(f"**Limitations**\n\n{brief.limitations}")

    with st.expander("📝 Executive Summary", expanded=True):
        st.write(brief.executive_summary)

    with st.expander(f"📚 Citations ({len(brief.citations)})"):
        for i, c in enumerate(brief.citations, start=1):
            st.markdown(f"**{i}.** {c.raw_text}")

    with st.expander("💡 Key Insights"):
        st.markdown("**Business Insights**")
        for item in brief.key_insights.business_insights:
            st.markdown(f"- {item}")
        st.markdown("**Future Work**")
        for item in brief.key_insights.future_work:
            st.markdown(f"- {item}")
        st.markdown("**Applications**")
        for item in brief.key_insights.applications:
            st.markdown(f"- {item}")

    with st.expander("⭐ Review Scores"):
        for agent_name, score in brief.review_scores.items():
            st.markdown(f"- **{agent_name}:** {score}/10")
        st.markdown(f"- **Retry counters:** `{state.retry_snapshot()}`")

    st.write("")
    md_report = render_markdown_report(brief)
    col_a, col_b = st.columns(2)
    with col_a:
        st.download_button(
            "⬇️ Download Research Brief (Markdown)",
            data=md_report,
            file_name="research_brief.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with col_b:
        st.download_button(
            "⬇️ Download Structured Data (JSON)",
            data=json.dumps(brief.model_dump(), indent=2, default=str),
            file_name="research_brief.json",
            mime="application/json",
            use_container_width=True,
        )


def main() -> None:
    render_header()
    render_sidebar()

    settings = get_settings()
    if not settings.has_api_key:
        st.warning(
            "⚠️ `OPENAI_API_KEY` is not set. Copy `.env.example` to `.env` and add your key "
            "before running an analysis."
        )

    uploaded_file = st.file_uploader("Upload a research paper (PDF)", type=["pdf"])

    if uploaded_file is not None:
        st.info(f"📄 **{uploaded_file.name}** ready for analysis ({uploaded_file.size / 1024:.1f} KB)")

        if st.button("🚀 Analyze Paper", type="primary"):
            with tempfile.TemporaryDirectory() as tmp_dir:
                pdf_path = Path(tmp_dir) / uploaded_file.name
                pdf_path.write_bytes(uploaded_file.getvalue())

                try:
                    with st.spinner("Running multi-agent analysis pipeline..."):
                        final_state = run_pipeline_with_progress(str(pdf_path))
                except PDFReadError as exc:
                    st.error(f"PDF processing error: {exc}")
                    return
                except Exception as exc:  # noqa: BLE001
                    logger.exception("Pipeline failed")
                    st.error(f"Pipeline failed: {exc}")
                    return

                st.write("---")
                render_results(final_state)


if __name__ == "__main__":
    main()
