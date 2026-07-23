"""
utils.py
========
Cross-cutting infrastructure layer shared by every other module:

    * `Settings`      -- typed, validated configuration loaded from `.env`.
    * `get_logger`    -- rich, structured console logging.
    * `llm_retry`     -- tenacity-backed retry decorator for transient
                          failures (rate limits, timeouts, connection
                          errors) on outbound LLM calls. This is
                          deliberately separate from the *business* retry
                          loop (Review Agent regeneration) which is modeled
                          explicitly in the graph via `state.py` counters.
    * Text helpers    -- truncation, word counting.
    * Report helpers  -- Markdown rendering of the final ResearchBrief.

Keeping all of this in one well-tested module avoids the common anti-
pattern of scattering `os.getenv(...)` calls and ad-hoc `print()` logging
across the codebase.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from rich.logging import RichHandler
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from models import ResearchBrief


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
class Settings(BaseSettings):
    """Typed application configuration, loaded from environment variables
    and/or a local `.env` file. Never hardcode secrets in source code --
    everything flows through here.
    """

    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4o-mini", alias="OPENAI_MODEL")
    openai_temperature: float = Field(default=0.2, alias="OPENAI_TEMPERATURE")

    # Business-level regeneration cap (Review Agent score < 7 loop).
    max_retries: int = Field(default=2, alias="MAX_RETRIES")

    # Low-level transient-failure retry cap (network/rate-limit errors).
    llm_max_attempts: int = Field(default=4, alias="LLM_MAX_ATTEMPTS")

    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    @property
    def has_api_key(self) -> bool:
        """Whether an OpenAI API key has been configured."""
        return bool(self.openai_api_key.strip())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached, process-wide `Settings` instance.

    Cached via `lru_cache` so `.env` is parsed exactly once per process,
    while still being easy to reset in tests via
    `get_settings.cache_clear()`.
    """
    return Settings()


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
_CONFIGURED_LOGGERS: set[str] = set()


def get_logger(name: str) -> logging.Logger:
    """Return a configured module-level logger with Rich console output.

    Ensures handlers are only attached once per logger name, even if this
    function is called repeatedly (important in Streamlit, which
    re-executes the script on every rerun).
    """
    logger = logging.getLogger(name)
    if name not in _CONFIGURED_LOGGERS:
        level = getattr(logging, get_settings().log_level.upper(), logging.INFO)
        handler = RichHandler(
            show_time=True,
            show_path=False,
            markup=True,
            rich_tracebacks=True,
        )
        handler.setFormatter(logging.Formatter("%(name)s | %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = False
        _CONFIGURED_LOGGERS.add(name)
    return logger


_module_logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Retry decorator for outbound LLM / network calls
# ---------------------------------------------------------------------------
class TransientLLMError(Exception):
    """Raised (or wrapped) for retryable failures: rate limits, timeouts,
    connection resets. Distinguishes retryable infrastructure failures from
    permanent, non-retryable errors (e.g. malformed prompts, auth errors)."""


def _log_retry_attempt(retry_state) -> None:  # noqa: ANN001 - tenacity callback signature
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    _module_logger.warning(
        "Retrying LLM call (attempt %d) after error: %s",
        retry_state.attempt_number,
        exc,
    )


def llm_retry(func):
    """Decorator applying exponential-backoff retry to a function that
    performs an outbound LLM call.

    Retries on network/rate-limit style failures up to
    `Settings.llm_max_attempts` times, with exponential backoff + jitter,
    then re-raises the final exception so the caller's own error handling
    (e.g. node-level try/except in `workflow.py`) can take over.
    """
    settings = get_settings()
    decorator = retry(
        reraise=True,
        stop=stop_after_attempt(max(settings.llm_max_attempts, 1)),
        wait=wait_exponential_jitter(initial=1, max=20),
        retry=retry_if_exception_type(Exception),
        before_sleep=_log_retry_attempt,
    )
    return decorator(func)


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------
def truncate_text(text: str, max_chars: int = 12000) -> str:
    """Truncate long text safely to keep prompts within token budget.

    Keeps the head and tail of the document, which typically contain the
    title/abstract/intro and conclusion/references -- the most information
    dense sections of a research paper.
    """
    if len(text) <= max_chars:
        return text
    head = text[: int(max_chars * 0.7)]
    tail = text[-int(max_chars * 0.3):]
    return f"{head}\n\n... [TRUNCATED FOR LENGTH] ...\n\n{tail}"


def word_count(text: str) -> int:
    """Return the number of whitespace-delimited words in `text`."""
    return len(text.split())


def ensure_dir(path: str) -> Path:
    """Create directory (and parents) if it does not exist, return Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------
def render_markdown_report(brief: ResearchBrief) -> str:
    """Render a `ResearchBrief` as a polished Markdown document."""
    authors = ", ".join(brief.authors) if brief.authors else "Unknown"
    year = brief.publication_year or "Unknown"

    citations_md = "\n".join(
        f"{i + 1}. {c.raw_text}" for i, c in enumerate(brief.citations)
    ) or "_No citations extracted._"

    business_md = "\n".join(f"- {item}" for item in brief.key_insights.business_insights) or "_None identified._"
    future_md = "\n".join(f"- {item}" for item in brief.key_insights.future_work) or "_None identified._"
    apps_md = "\n".join(f"- {item}" for item in brief.key_insights.applications) or "_None identified._"

    scores_md = "\n".join(
        f"| {agent} | {score}/10 |" for agent, score in brief.review_scores.items()
    ) or "| - | - |"

    return f"""# Research Brief: {brief.title}

**Authors:** {authors}
**Publication Year:** {year}
**Generated:** {brief.generated_at.strftime('%Y-%m-%d %H:%M UTC')}
**Average Review Score:** {brief.average_review_score}/10

---

## 1. Problem Statement
{brief.problem_statement}

## 2. Methodology
{brief.methodology}

## 3. Dataset
{brief.dataset}

## 4. Experiments
{brief.experiments}

## 5. Results
{brief.results}

## 6. Limitations
{brief.limitations}

## 7. Executive Summary
{brief.executive_summary}

## 8. Citations
{citations_md}

## 9. Key Insights

### Business Insights
{business_md}

### Future Work
{future_md}

### Applications
{apps_md}

## 10. Review Scores

| Agent | Score |
|---|---|
{scores_md}

---
*Generated automatically by the AI-Powered Research Paper Analyzer (LangGraph multi-agent pipeline).*
"""
