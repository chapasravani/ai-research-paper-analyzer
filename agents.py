"""
agents.py
=========
Concrete agent implementations. Each agent is a thin, testable function
that wraps a single structured LLM call using LangChain's
`with_structured_output`, guaranteeing the response conforms to the
corresponding Pydantic model.

Every outbound LLM call is wrapped in `@llm_retry` (tenacity-backed
exponential backoff) to absorb transient infrastructure failures -- rate
limits, timeouts, connection resets -- independently of the *business*
retry loop (Review Agent regeneration), which is modeled explicitly via
counters in `state.py` and orchestrated in `workflow.py`.

All agents share one underlying `ChatOpenAI` client factory (GPT-4o-mini
by default) for consistency and cost-efficiency.
"""

from __future__ import annotations

import json
from typing import Optional

from langchain_openai import ChatOpenAI

from models import (
    CitationList,
    ExecutiveSummary,
    KeyInsights,
    PaperAnalysis,
    PaperMetadata,
    ReviewResult,
)
from prompts import (
    CITATION_EXTRACTION_PROMPT,
    KEY_INSIGHT_PROMPT,
    METADATA_EXTRACTION_PROMPT,
    PAPER_ANALYZER_PROMPT,
    REVIEW_AGENT_PROMPT,
    SUMMARY_PROMPT,
    feedback_section,
)
from utils import get_logger, get_settings, llm_retry, truncate_text, word_count

logger = get_logger(__name__)


def _get_llm(temperature: Optional[float] = None) -> ChatOpenAI:
    """Factory for a configured ChatOpenAI client.

    Created lazily (not at import time) so the module can be imported
    safely even before `OPENAI_API_KEY` is set (e.g. during testing), and
    so each call can pick up the latest settings.
    """
    settings = get_settings()
    return ChatOpenAI(
        model=settings.openai_model,
        temperature=settings.openai_temperature if temperature is None else temperature,
        api_key=settings.openai_api_key or None,
    )


# ---------------------------------------------------------------------------
# Boss Agent (metadata extraction)
# ---------------------------------------------------------------------------
@llm_retry
def extract_metadata(raw_text: str) -> PaperMetadata:
    """Extract title / authors / publication year from the paper text."""
    logger.info("Boss Agent: extracting paper metadata")
    llm = _get_llm(temperature=0.0)
    structured_llm = llm.with_structured_output(PaperMetadata)
    prompt = METADATA_EXTRACTION_PROMPT.format(raw_text=truncate_text(raw_text, 6000))
    result: PaperMetadata = structured_llm.invoke(prompt)
    logger.info(
        "Boss Agent: extracted title='%s' with %d author(s)",
        result.title,
        len(result.authors),
    )
    return result


# ---------------------------------------------------------------------------
# Paper Analyzer Agent
# ---------------------------------------------------------------------------
@llm_retry
def analyze_paper(raw_text: str, feedback: Optional[str] = None) -> PaperAnalysis:
    """Produce a structured technical analysis of the paper."""
    logger.info("Paper Analyzer Agent: analyzing paper%s", " (retry)" if feedback else "")
    llm = _get_llm()
    structured_llm = llm.with_structured_output(PaperAnalysis)
    prompt = PAPER_ANALYZER_PROMPT.format(
        raw_text=truncate_text(raw_text),
        feedback_section=feedback_section(feedback),
    )
    result: PaperAnalysis = structured_llm.invoke(prompt)
    return result


# ---------------------------------------------------------------------------
# Summary Agent
# ---------------------------------------------------------------------------
@llm_retry
def generate_summary(analysis: PaperAnalysis, feedback: Optional[str] = None) -> ExecutiveSummary:
    """Generate a 150-200 word executive summary from the structured analysis."""
    logger.info("Summary Agent: generating executive summary%s", " (retry)" if feedback else "")
    llm = _get_llm()
    structured_llm = llm.with_structured_output(ExecutiveSummary)
    prompt = SUMMARY_PROMPT.format(
        analysis_json=analysis.model_dump_json(indent=2),
        feedback_section=feedback_section(feedback),
    )
    result: ExecutiveSummary = structured_llm.invoke(prompt)
    result.word_count = word_count(result.summary)
    return result


# ---------------------------------------------------------------------------
# Citation Agent
# ---------------------------------------------------------------------------
@llm_retry
def extract_citations(raw_text: str, feedback: Optional[str] = None) -> CitationList:
    """Extract all references/citations from the paper as structured JSON."""
    logger.info("Citation Agent: extracting citations%s", " (retry)" if feedback else "")
    llm = _get_llm(temperature=0.0)
    structured_llm = llm.with_structured_output(CitationList)
    prompt = CITATION_EXTRACTION_PROMPT.format(
        raw_text=truncate_text(raw_text, 14000),
        feedback_section=feedback_section(feedback),
    )
    result: CitationList = structured_llm.invoke(prompt)
    result.total_count = len(result.citations)
    return result


# ---------------------------------------------------------------------------
# Key Insight Agent
# ---------------------------------------------------------------------------
@llm_retry
def generate_insights(analysis: PaperAnalysis, feedback: Optional[str] = None) -> KeyInsights:
    """Generate business insights, future work, and applications."""
    logger.info("Key Insight Agent: generating insights%s", " (retry)" if feedback else "")
    llm = _get_llm(temperature=0.4)
    structured_llm = llm.with_structured_output(KeyInsights)
    prompt = KEY_INSIGHT_PROMPT.format(
        analysis_json=analysis.model_dump_json(indent=2),
        feedback_section=feedback_section(feedback),
    )
    result: KeyInsights = structured_llm.invoke(prompt)
    return result


# ---------------------------------------------------------------------------
# Review Agent
# ---------------------------------------------------------------------------
@llm_retry
def review_output(agent_name: str, output_model, source_context: str) -> ReviewResult:
    """Review any upstream agent's structured output and return a score + feedback.

    Args:
        agent_name: Human-readable name of the agent being reviewed
            (e.g. "Paper Analyzer Agent").
        output_model: The Pydantic model instance produced by that agent.
        source_context: Raw paper text (or relevant excerpt) used to
            ground the review and catch hallucinations.
    """
    logger.info("Review Agent: reviewing output of %s", agent_name)
    llm = _get_llm(temperature=0.0)
    structured_llm = llm.with_structured_output(ReviewResult)
    output_json = json.dumps(output_model.model_dump(), indent=2, default=str)
    prompt = REVIEW_AGENT_PROMPT.format(
        agent_name=agent_name,
        output_json=output_json,
        source_context=truncate_text(source_context, 6000),
    )
    result: ReviewResult = structured_llm.invoke(prompt)
    result.agent_reviewed = agent_name
    result.approved = result.score >= 7
    logger.info(
        "Review Agent: %s scored %d/10 (%s)",
        agent_name,
        result.score,
        result.verdict_label,
    )
    return result
