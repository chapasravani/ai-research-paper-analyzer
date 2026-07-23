"""
models.py
=========
Pydantic v2 data models used across the AI Research Paper Analyzer.

These models define the strict, validated schema for every artifact that
flows through the LangGraph pipeline: paper metadata, structured analysis,
review verdicts, executive summaries, citations, key insights and the
final research brief.

Design rationale
-----------------
Using Pydantic models instead of loose dicts gives us:
    * Automatic validation of LLM structured outputs (fail fast, fail loud).
    * Self-documenting contracts between agents -- the model IS the spec.
    * Safe, deterministic serialization to JSON / Markdown for reporting.
    * Field-level constraints (e.g. review score bounds) enforced once,
      centrally, instead of scattered `if` checks in business logic.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


class PaperMetadata(BaseModel):
    """Bibliographic metadata extracted from the paper."""

    title: str = Field(description="Full title of the research paper.")
    authors: List[str] = Field(
        default_factory=list, description="List of author names, in order."
    )
    publication_year: Optional[str] = Field(
        default=None, description="Year of publication, if identifiable."
    )

    @field_validator("title")
    @classmethod
    def _title_not_blank(cls, value: str) -> str:
        cleaned = value.strip()
        return cleaned if cleaned else "Untitled Paper"


class PaperAnalysis(BaseModel):
    """Structured technical breakdown of the paper produced by the
    Paper Analyzer Agent."""

    research_problem: str = Field(
        description="The core research problem / question the paper addresses."
    )
    objectives: List[str] = Field(
        default_factory=list, description="Explicit objectives / contributions."
    )
    methodology: str = Field(description="Methodology / approach used by the authors.")
    dataset: str = Field(description="Dataset(s) used, including size and source.")
    experiments: str = Field(description="Description of experiments conducted.")
    results: str = Field(description="Key quantitative / qualitative results.")
    limitations: str = Field(description="Stated or inferred limitations of the work.")


class ExecutiveSummary(BaseModel):
    """150-200 word executive summary produced by the Summary Agent."""

    summary: str = Field(description="Executive summary text, 150-200 words.")
    word_count: int = Field(default=0, description="Computed word count of the summary.")

    @property
    def is_within_target_length(self) -> bool:
        """Whether the summary falls within the requested 150-200 word band."""
        return 150 <= self.word_count <= 200


class Citation(BaseModel):
    """A single normalized citation / reference entry."""

    raw_text: str = Field(description="Original raw reference string as found in the paper.")
    authors: Optional[str] = Field(default=None, description="Author(s) of the cited work.")
    title: Optional[str] = Field(default=None, description="Title of the cited work.")
    year: Optional[str] = Field(default=None, description="Publication year of the citation.")
    venue: Optional[str] = Field(
        default=None, description="Journal / conference / publisher of the citation."
    )


class CitationList(BaseModel):
    """Collection of citations produced by the Citation Agent."""

    citations: List[Citation] = Field(default_factory=list)
    total_count: int = Field(default=0)


class KeyInsights(BaseModel):
    """Forward-looking, business-oriented insights produced by the Key Insight Agent."""

    business_insights: List[str] = Field(default_factory=list)
    future_work: List[str] = Field(default_factory=list)
    applications: List[str] = Field(default_factory=list)


class ReviewResult(BaseModel):
    """Verdict produced by the Review Agent for a given upstream agent output."""

    agent_reviewed: str = Field(description="Name of the agent whose output was reviewed.")
    score: int = Field(ge=1, le=10, description="Quality score from 1 (worst) to 10 (best).")
    feedback: str = Field(description="Specific, actionable feedback for improvement.")
    approved: bool = Field(description="True if score >= 7, i.e. no regeneration needed.")

    @property
    def verdict_label(self) -> str:
        """Human-readable verdict for logs / UI badges."""
        return "APPROVED" if self.approved else "REJECTED"


class ResearchBrief(BaseModel):
    """Final consolidated research brief assembled by the Boss Agent."""

    title: str
    authors: List[str] = Field(default_factory=list)
    publication_year: Optional[str] = None
    problem_statement: str
    methodology: str
    dataset: str
    experiments: str
    results: str
    limitations: str
    executive_summary: str
    citations: List[Citation] = Field(default_factory=list)
    key_insights: KeyInsights
    review_scores: dict[str, int] = Field(
        default_factory=dict,
        description="Mapping of agent name -> final review score achieved.",
    )
    generated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="UTC timestamp when the brief was assembled.",
    )

    @property
    def average_review_score(self) -> float:
        """Mean of all recorded review scores, or 0.0 if none exist."""
        if not self.review_scores:
            return 0.0
        return round(sum(self.review_scores.values()) / len(self.review_scores), 2)
