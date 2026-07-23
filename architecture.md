# Architecture

## Overview

The AI-Powered Research Paper Analyzer is a multi-agent pipeline built on
**LangGraph's `StateGraph`**. A single typed Pydantic state object
(`ResearchState`) flows through a directed graph of agent nodes. Each
generative agent is paired with a **Review Agent** checkpoint that scores
the output (1-10) and triggers automatic regeneration when the score falls
below `7`, up to `MAX_RETRIES` attempts per stage (default `2`, configurable
via `.env`).

The architecture separates two distinct kinds of retry, which is a
deliberate design choice that distinguishes this implementation from a
toy example:

1. **Business retry loop** (quality-driven) — modeled explicitly as graph
   edges + per-stage counters in `ResearchState`. Triggered when the
   Review Agent scores an output below `7/10`.
2. **Infrastructure retry** (resilience-driven) — handled transparently by
   the `@llm_retry` tenacity decorator in `utils.py`, wrapping every
   outbound LLM call with exponential backoff + jitter. Triggered by
   transient failures: rate limits, timeouts, connection resets.

Conflating these two would make the graph harder to reason about; keeping
them separate means the LangGraph topology only ever represents *business*
decisions, while low-level resilience is an orthogonal concern.

## Layered Design

```
┌─────────────────────────────────────────────────────────────┐
│  Presentation Layer        streamlit_app.py / app.py (CLI)   │
├─────────────────────────────────────────────────────────────┤
│  Orchestration Layer        workflow.py (LangGraph StateGraph)│
├─────────────────────────────────────────────────────────────┤
│  Agent Layer                agents.py (LLM-backed functions)  │
├─────────────────────────────────────────────────────────────┤
│  Domain Layer                models.py / state.py (Pydantic)  │
├─────────────────────────────────────────────────────────────┤
│  Infrastructure Layer        utils.py (settings, logging,     │
│                              retry) / pdf_reader.py            │
└─────────────────────────────────────────────────────────────┘
```

Dependencies only point downward: `workflow.py` depends on `agents.py`,
which depends on `models.py` / `prompts.py` / `utils.py`. Nothing in the
domain or infrastructure layers imports upward from orchestration or
presentation, keeping the core logic UI-agnostic and independently
testable.

## Components

| Module | Responsibility |
|---|---|
| `pdf_reader.py` | Extracts ordered, cleaned text from the uploaded PDF. |
| `models.py` | Pydantic schemas for every agent's structured output. |
| `state.py` | The typed `ResearchState` graph schema + retry counters. |
| `prompts.py` | All LLM prompt templates, decoupled from agent logic. |
| `agents.py` | LLM-backed agent functions (`with_structured_output` + `@llm_retry`). |
| `workflow.py` | `StateGraph` construction: nodes, edges, conditional routing. |
| `app.py` | CLI entry point. |
| `streamlit_app.py` | Interactive dark-themed web UI. |
| `utils.py` | Typed `Settings`, Rich logging, retry decorator, text/report helpers. |

## Graph Flowchart

```mermaid
flowchart TD
    Start([User Uploads PDF]) --> PDF[PDF Reader\nExtract & Clean Text]
    PDF --> Boss1["Boss Agent\n(Extract Metadata)"]

    Boss1 --> Analyzer["Paper Analyzer Agent\nProblem / Objectives / Methodology\nDataset / Experiments / Results / Limitations"]
    Analyzer --> ReviewA{{"Review Agent\nScore Analysis"}}
    ReviewA -- "score < 7 & retries < MAX" --> Analyzer
    ReviewA -- "score >= 7 or retries exhausted" --> Summary

    Summary["Summary Agent\n150-200 word Executive Summary"] --> ReviewS{{"Review Agent\nScore Summary"}}
    ReviewS -- "score < 7 & retries < MAX" --> Summary
    ReviewS -- "score >= 7 or retries exhausted" --> Citation

    Citation["Citation Agent\nExtract Structured References"] --> ReviewC{{"Review Agent\nScore Citations"}}
    ReviewC -- "score < 7 & retries < MAX" --> Citation
    ReviewC -- "score >= 7 or retries exhausted" --> Insight

    Insight["Key Insight Agent\nBusiness Insights / Future Work / Applications"] --> ReviewI{{"Review Agent\nScore Insights"}}
    ReviewI -- "score < 7 & retries < MAX" --> Insight
    ReviewI -- "score >= 7 or retries exhausted" --> Boss2

    Boss2["Boss Agent\nAssemble Final Research Brief"] --> Output([Research Brief\nMarkdown + JSON])

    style Boss1 fill:#7c5cff,color:#fff
    style Boss2 fill:#7c5cff,color:#fff
    style ReviewA fill:#eab308,color:#111
    style ReviewS fill:#eab308,color:#111
    style ReviewC fill:#eab308,color:#111
    style ReviewI fill:#eab308,color:#111
    style Output fill:#22c55e,color:#111
```

## Retry Architecture

```mermaid
flowchart LR
    subgraph Business Retry Loop - graph-level
        A[Agent Node] --> R{Review Agent}
        R -- score < 7, retries < MAX_RETRIES --> A
        R -- score >= 7 or retries exhausted --> N[Next Stage]
    end

    subgraph Infrastructure Retry - function-level
        C["@llm_retry wrapped call"] -- transient error --> W[Exponential backoff + jitter]
        W --> C
        C -- success or attempts exhausted --> D[Return / raise]
    end
```

## State Schema (`ResearchState`)

```mermaid
classDiagram
    class ResearchState {
        +str pdf_path
        +str raw_text
        +PaperMetadata metadata
        +str current_stage
        +PaperAnalysis analysis
        +ReviewResult analysis_review
        +int analysis_retry_count
        +ExecutiveSummary summary
        +ReviewResult summary_review
        +int summary_retry_count
        +CitationList citation_list
        +ReviewResult citations_review
        +int citations_retry_count
        +KeyInsights insights
        +ReviewResult insights_review
        +int insights_retry_count
        +ResearchBrief final_brief
        +List~str~ errors
        +List~str~ log
        +retry_snapshot() dict
    }
```

## Configuration Model

```mermaid
classDiagram
    class Settings {
        +str openai_api_key
        +str openai_model
        +float openai_temperature
        +int max_retries
        +int llm_max_attempts
        +str log_level
        +has_api_key bool
    }
```

`Settings` (in `utils.py`) is a `pydantic_settings.BaseSettings` subclass,
cached process-wide via `get_settings()`. This replaces scattered
`os.getenv()` calls with a single, validated, typed configuration object
consumed by `agents.py`, `state.py`, `app.py`, and `streamlit_app.py`.

## Design Decisions

1. **Pydantic-typed state** — `ResearchState` is a `BaseModel`, giving
   runtime validation on every node transition instead of loosely-typed
   dictionaries.
2. **Structured outputs everywhere** — every agent uses
   `ChatOpenAI.with_structured_output(PydanticModel)` so responses are
   guaranteed to match their schema, eliminating brittle JSON parsing.
3. **Conditional retry edges** — each Review Agent checkpoint has its own
   router function and retry counter, capped independently at
   `MAX_RETRIES`, preventing infinite loops while allowing self-correction.
4. **Two-tier retry strategy** — business regeneration (graph-level) is
   kept fully separate from infrastructure resilience (`@llm_retry`,
   function-level), so each concern can be tuned and tested independently.
5. **Typed configuration** — `Settings` centralizes all environment
   variables with validation and sane defaults, rather than scattering
   `os.getenv` calls across modules.
6. **Structured, leveled logging** — Rich-backed logging (`get_logger`)
   gives readable, colorized console output in both the CLI and Streamlit
   contexts, with consistent formatting across modules.
7. **Separation of concerns** — prompts, models, agents, state, and graph
   wiring live in separate modules so each can be tested and evolved
   independently.
8. **Graceful degradation** — node-level `try/except` blocks capture
   failures into `state.errors` without crashing the whole run wherever
   feasible; the CLI and Streamlit UI both surface these errors to the
   user.
