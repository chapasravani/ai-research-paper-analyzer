"""
prompts.py
==========
Centralized prompt templates for every agent in the pipeline. Keeping
prompts here (separate from agent logic) makes them easy to iterate on,
version, and unit test independently of LLM call plumbing.

Every prompt follows the same structure: role framing -> explicit task
contract -> optional feedback-from-review section -> source content. This
consistency makes prompts easier to audit and regression-test.
"""

from __future__ import annotations

from typing import Optional

METADATA_EXTRACTION_PROMPT = """You are a precise bibliographic metadata extractor.

Given the raw text of a research paper below, extract:
- The full title
- The list of authors (in the order they appear)
- The publication year (if identifiable from the text, e.g. copyright notice,
  venue, or footer; otherwise return null)

Return ONLY the structured data requested. If information is genuinely not
present in the text, use your best reasonable inference or leave it empty.

PAPER TEXT:
{raw_text}
"""


PAPER_ANALYZER_PROMPT = """You are a Senior Research Scientist performing a rigorous
technical analysis of an academic paper. Read the paper text below carefully and
extract the following sections, writing in clear, precise, technical prose:

1. research_problem: The core research problem / question being addressed.
2. objectives: A list of the explicit objectives or contributions claimed by the authors.
3. methodology: The approach, models, algorithms or theoretical framework used.
4. dataset: The dataset(s) used -- name, size, source, and any preprocessing.
5. experiments: The experimental setup, baselines compared against, and evaluation protocol.
6. results: The key quantitative and/or qualitative results, including any notable metrics.
7. limitations: Limitations explicitly stated by the authors, or clearly inferable from the text.

Be specific and grounded in the paper's actual content. Do not fabricate numbers
or claims that are not supported by the text.

{feedback_section}

PAPER TEXT:
{raw_text}
"""


SUMMARY_PROMPT = """You are a scientific writer producing an executive summary for
busy technical decision-makers (e.g. engineering leaders, product managers).

Using the structured analysis of the paper below, write a single executive summary
paragraph of EXACTLY 150 to 200 words. It must:
- Clearly state the problem, approach, and key results.
- Be understandable to a technically literate but non-specialist reader.
- Avoid jargon where possible; define it briefly when unavoidable.
- Contain no bullet points -- flowing prose only.

{feedback_section}

STRUCTURED ANALYSIS:
{analysis_json}
"""


CITATION_EXTRACTION_PROMPT = """You are a meticulous citation parser.

Below is the raw text of a research paper, which includes a references /
bibliography section (often near the end, sometimes labeled "References",
"Bibliography" or "Works Cited"). Extract EVERY citation entry you can find.

For each citation, extract, where identifiable:
- raw_text: the citation exactly as it appears (or as close as reasonably possible)
- authors
- title
- year
- venue (journal / conference / publisher)

If a field cannot be determined, leave it null -- do not fabricate data.
Return the total count of citations extracted.

{feedback_section}

PAPER TEXT:
{raw_text}
"""


KEY_INSIGHT_PROMPT = """You are a technology strategy consultant translating academic
research into actionable insight for industry stakeholders.

Based on the structured paper analysis below, generate:

1. business_insights: 3-5 concrete insights on the commercial or industrial
   relevance and impact of this research.
2. future_work: 3-5 promising directions for future research building on this work.
3. applications: 3-5 concrete real-world application scenarios where these
   findings/methods could be applied.

Be specific to THIS paper's actual content -- avoid generic statements.

{feedback_section}

STRUCTURED ANALYSIS:
{analysis_json}
"""


REVIEW_AGENT_PROMPT = """You are a strict, senior peer-reviewer / QA agent responsible
for quality-controlling the output of another AI agent in a multi-agent research
analysis pipeline.

Agent being reviewed: {agent_name}

Evaluate the output below against these criteria:
- Accuracy and grounding in the source paper (no hallucination).
- Completeness (all requested fields are meaningfully filled).
- Clarity and professional writing quality.
- Specificity (avoids vague, generic statements).

Give a score from 1 (very poor) to 10 (excellent). A score of 7 or above means
the output is acceptable and should be approved. Below 7 means it must be
regenerated, and you must provide specific, actionable feedback explaining
exactly what to fix.

OUTPUT TO REVIEW:
{output_json}

RELEVANT SOURCE CONTEXT (for grounding checks, may be truncated):
{source_context}
"""


def feedback_section(feedback: Optional[str]) -> str:
    """Format prior review feedback (if any) into a prompt-ready section."""
    if not feedback:
        return ""
    return (
        "IMPORTANT: A previous attempt at this task was reviewed and REJECTED "
        f"with the following feedback. You MUST address every point:\n{feedback}\n"
    )
