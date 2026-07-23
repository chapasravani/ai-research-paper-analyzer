"""
workflow.py
===========
LangGraph `StateGraph` definition wiring together the Boss, Paper Analyzer,
Summary, Citation, Key Insight and Review agents into a single self-healing
pipeline with conditional retry edges.

Graph topology
--------------
    START
      -> boss_init                (extract metadata)
      -> analyze_paper            (Paper Analyzer Agent)
      -> review_analysis          (Review Agent)
           -> [retry] analyze_paper            (score < 7, retries left)
           -> [continue] generate_summary
      -> generate_summary         (Summary Agent)
      -> review_summary           (Review Agent)
           -> [retry] generate_summary
           -> [continue] extract_citations
      -> extract_citations        (Citation Agent)
      -> review_citations         (Review Agent)
           -> [retry] extract_citations
           -> [continue] generate_insights
      -> generate_insights        (Key Insight Agent)
      -> review_insights          (Review Agent)
           -> [retry] generate_insights
           -> [continue] boss_finalize
      -> boss_finalize            (Boss Agent assembles ResearchBrief)
      -> END
"""

from __future__ import annotations

from langgraph.graph import END, StateGraph

import agents
from models import KeyInsights, ResearchBrief
from state import MAX_RETRIES, ResearchState
from utils import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Node implementations
# ---------------------------------------------------------------------------
def boss_init(state: ResearchState) -> dict:
    """Boss Agent entry point: extracts bibliographic metadata and kicks off
    the pipeline."""
    try:
        metadata = agents.extract_metadata(state.raw_text)
        return {"metadata": metadata, "current_stage": "metadata_extracted"}
    except Exception as exc:  # noqa: BLE001
        logger.error("boss_init failed: %s", exc)
        return {
            "errors": [f"boss_init: {exc}"],
            "current_stage": "metadata_extraction_failed",
        }


def analyze_paper_node(state: ResearchState) -> dict:
    """Paper Analyzer Agent node. Uses prior review feedback on retry."""
    feedback = state.analysis_review.feedback if state.analysis_review else None
    try:
        analysis = agents.analyze_paper(state.raw_text, feedback=feedback)
        return {"analysis": analysis, "current_stage": "analysis_generated"}
    except Exception as exc:  # noqa: BLE001
        logger.error("analyze_paper_node failed: %s", exc)
        return {"errors": [f"analyze_paper_node: {exc}"]}


def review_analysis_node(state: ResearchState) -> dict:
    """Review Agent node for the Paper Analyzer Agent's output."""
    review = agents.review_output(
        "Paper Analyzer Agent", state.analysis, state.raw_text
    )
    new_count = state.analysis_retry_count
    if not review.approved and state.analysis_retry_count < MAX_RETRIES:
        new_count += 1
    return {"analysis_review": review, "analysis_retry_count": new_count}


def analysis_router(state: ResearchState) -> str:
    if (
        state.analysis_review
        and not state.analysis_review.approved
        and state.analysis_retry_count < MAX_RETRIES
    ):
        logger.info(
            "Routing: retrying Paper Analyzer Agent (attempt %d/%d)",
            state.analysis_retry_count,
            MAX_RETRIES,
        )
        return "retry"
    return "continue"


def generate_summary_node(state: ResearchState) -> dict:
    """Summary Agent node. Uses prior review feedback on retry."""
    feedback = state.summary_review.feedback if state.summary_review else None
    try:
        summary = agents.generate_summary(state.analysis, feedback=feedback)
        return {"summary": summary, "current_stage": "summary_generated"}
    except Exception as exc:  # noqa: BLE001
        logger.error("generate_summary_node failed: %s", exc)
        return {"errors": [f"generate_summary_node: {exc}"]}


def review_summary_node(state: ResearchState) -> dict:
    review = agents.review_output("Summary Agent", state.summary, state.raw_text)
    new_count = state.summary_retry_count
    if not review.approved and state.summary_retry_count < MAX_RETRIES:
        new_count += 1
    return {"summary_review": review, "summary_retry_count": new_count}


def summary_router(state: ResearchState) -> str:
    if (
        state.summary_review
        and not state.summary_review.approved
        and state.summary_retry_count < MAX_RETRIES
    ):
        logger.info(
            "Routing: retrying Summary Agent (attempt %d/%d)",
            state.summary_retry_count,
            MAX_RETRIES,
        )
        return "retry"
    return "continue"


def extract_citations_node(state: ResearchState) -> dict:
    """Citation Agent node. Uses prior review feedback on retry."""
    feedback = state.citations_review.feedback if state.citations_review else None
    try:
        citation_list = agents.extract_citations(state.raw_text, feedback=feedback)
        return {"citation_list": citation_list, "current_stage": "citations_extracted"}
    except Exception as exc:  # noqa: BLE001
        logger.error("extract_citations_node failed: %s", exc)
        return {"errors": [f"extract_citations_node: {exc}"]}


def review_citations_node(state: ResearchState) -> dict:
    review = agents.review_output(
        "Citation Agent", state.citation_list, state.raw_text
    )
    new_count = state.citations_retry_count
    if not review.approved and state.citations_retry_count < MAX_RETRIES:
        new_count += 1
    return {"citations_review": review, "citations_retry_count": new_count}


def citations_router(state: ResearchState) -> str:
    if (
        state.citations_review
        and not state.citations_review.approved
        and state.citations_retry_count < MAX_RETRIES
    ):
        logger.info(
            "Routing: retrying Citation Agent (attempt %d/%d)",
            state.citations_retry_count,
            MAX_RETRIES,
        )
        return "retry"
    return "continue"


def generate_insights_node(state: ResearchState) -> dict:
    """Key Insight Agent node. Uses prior review feedback on retry."""
    feedback = state.insights_review.feedback if state.insights_review else None
    try:
        insights = agents.generate_insights(state.analysis, feedback=feedback)
        return {"insights": insights, "current_stage": "insights_generated"}
    except Exception as exc:  # noqa: BLE001
        logger.error("generate_insights_node failed: %s", exc)
        return {"errors": [f"generate_insights_node: {exc}"]}


def review_insights_node(state: ResearchState) -> dict:
    review = agents.review_output(
        "Key Insight Agent", state.insights, state.raw_text
    )
    new_count = state.insights_retry_count
    if not review.approved and state.insights_retry_count < MAX_RETRIES:
        new_count += 1
    return {"insights_review": review, "insights_retry_count": new_count}


def insights_router(state: ResearchState) -> str:
    if (
        state.insights_review
        and not state.insights_review.approved
        and state.insights_retry_count < MAX_RETRIES
    ):
        logger.info(
            "Routing: retrying Key Insight Agent (attempt %d/%d)",
            state.insights_retry_count,
            MAX_RETRIES,
        )
        return "retry"
    return "continue"


def boss_finalize_node(state: ResearchState) -> dict:
    """Boss Agent final step: assemble the consolidated ResearchBrief."""
    try:
        metadata = state.metadata
        analysis = state.analysis
        summary = state.summary
        citation_list = state.citation_list
        insights = state.insights

        review_scores: dict[str, int] = {}
        for label, review in (
            ("Paper Analyzer Agent", state.analysis_review),
            ("Summary Agent", state.summary_review),
            ("Citation Agent", state.citations_review),
            ("Key Insight Agent", state.insights_review),
        ):
            if review:
                review_scores[label] = review.score

        brief = ResearchBrief(
            title=metadata.title if metadata else "Unknown Title",
            authors=metadata.authors if metadata else [],
            publication_year=metadata.publication_year if metadata else None,
            problem_statement=analysis.research_problem if analysis else "",
            methodology=analysis.methodology if analysis else "",
            dataset=analysis.dataset if analysis else "",
            experiments=analysis.experiments if analysis else "",
            results=analysis.results if analysis else "",
            limitations=analysis.limitations if analysis else "",
            executive_summary=summary.summary if summary else "",
            citations=citation_list.citations if citation_list else [],
            key_insights=insights if insights else _empty_key_insights(),
            review_scores=review_scores,
        )
        logger.info(
            "Boss Agent: final brief assembled (avg review score = %.2f/10)",
            brief.average_review_score,
        )
        return {"final_brief": brief, "current_stage": "completed"}
    except Exception as exc:  # noqa: BLE001
        logger.error("boss_finalize_node failed: %s", exc)
        return {"errors": [f"boss_finalize_node: {exc}"], "current_stage": "failed"}


def _empty_key_insights() -> KeyInsights:
    """Fallback empty KeyInsights if the Key Insight Agent produced nothing."""
    return KeyInsights(business_insights=[], future_work=[], applications=[])


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------
def build_graph():
    """Construct and compile the LangGraph StateGraph for the pipeline."""
    graph = StateGraph(ResearchState)

    graph.add_node("boss_init", boss_init)
    graph.add_node("analyze_paper", analyze_paper_node)
    graph.add_node("review_analysis", review_analysis_node)
    graph.add_node("generate_summary", generate_summary_node)
    graph.add_node("review_summary", review_summary_node)
    graph.add_node("extract_citations", extract_citations_node)
    graph.add_node("review_citations", review_citations_node)
    graph.add_node("generate_insights", generate_insights_node)
    graph.add_node("review_insights", review_insights_node)
    graph.add_node("boss_finalize", boss_finalize_node)

    graph.set_entry_point("boss_init")

    graph.add_edge("boss_init", "analyze_paper")
    graph.add_edge("analyze_paper", "review_analysis")
    graph.add_conditional_edges(
        "review_analysis",
        analysis_router,
        {"retry": "analyze_paper", "continue": "generate_summary"},
    )

    graph.add_edge("generate_summary", "review_summary")
    graph.add_conditional_edges(
        "review_summary",
        summary_router,
        {"retry": "generate_summary", "continue": "extract_citations"},
    )

    graph.add_edge("extract_citations", "review_citations")
    graph.add_conditional_edges(
        "review_citations",
        citations_router,
        {"retry": "extract_citations", "continue": "generate_insights"},
    )

    graph.add_edge("generate_insights", "review_insights")
    graph.add_conditional_edges(
        "review_insights",
        insights_router,
        {"retry": "generate_insights", "continue": "boss_finalize"},
    )

    graph.add_edge("boss_finalize", END)

    compiled = graph.compile()
    logger.info("LangGraph pipeline compiled successfully")
    return compiled
