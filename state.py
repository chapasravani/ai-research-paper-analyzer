"""
state.py
========
Typed state schema for the LangGraph workflow, implemented as a Pydantic
v2 `BaseModel`.

LangGraph accepts a Pydantic model as the graph's state schema. Every
node receives a fully validated `ResearchState` instance and returns a
partial dict of updates, which LangGraph merges back into the state
(using the reducers declared via `Annotated` where present, e.g.
`errors` / `log`).

The business-level retry cap (`MAX_RETRIES`) is sourced from the typed
`Settings` object in `utils.py` rather than hardcoded, so it can be tuned
per-environment via `.env` without touching code.
"""

from __future__ import annotations

import operator
from typing import Annotated, List, Optional

from pydantic import BaseModel, Field

from models import (
    CitationList,
    ExecutiveSummary,
    KeyInsights,
    PaperAnalysis,
    PaperMetadata,
    ResearchBrief,
    ReviewResult,
)
from utils import get_settings

# Business-level cap on Review-Agent-triggered regenerations, per stage.
MAX_RETRIES: int = get_settings().max_retries


class ResearchState(BaseModel):
    """Shared, typed state threaded through every node of the graph."""

    # --- Input -----------------------------------------------------------
    pdf_path: str
    raw_text: str = ""

    # --- Boss agent / metadata --------------------------------------------
    metadata: Optional[PaperMetadata] = None
    current_stage: str = "initialized"

    # --- Paper Analyzer Agent ---------------------------------------------
    analysis: Optional[PaperAnalysis] = None
    analysis_review: Optional[ReviewResult] = None
    analysis_retry_count: int = 0

    # --- Summary Agent -----------------------------------------------------
    summary: Optional[ExecutiveSummary] = None
    summary_review: Optional[ReviewResult] = None
    summary_retry_count: int = 0

    # --- Citation Agent ------------------------------------------------------
    citation_list: Optional[CitationList] = None
    citations_review: Optional[ReviewResult] = None
    citations_retry_count: int = 0

    # --- Key Insight Agent ---------------------------------------------------
    insights: Optional[KeyInsights] = None
    insights_review: Optional[ReviewResult] = None
    insights_retry_count: int = 0

    # --- Boss agent final output --------------------------------------------
    final_brief: Optional[ResearchBrief] = None

    # --- Bookkeeping ---------------------------------------------------------
    errors: Annotated[List[str], operator.add] = Field(default_factory=list)
    log: Annotated[List[str], operator.add] = Field(default_factory=list)

    model_config = {"arbitrary_types_allowed": True}

    def retry_snapshot(self) -> dict[str, int]:
        """Convenience helper: current retry counters, for logging/debug UI."""
        return {
            "analysis": self.analysis_retry_count,
            "summary": self.summary_retry_count,
            "citations": self.citations_retry_count,
            "insights": self.insights_retry_count,
        }
