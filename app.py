"""
app.py
======
Command-line entry point for the AI-Powered Research Paper Analyzer.

Usage:
    python app.py path/to/paper.pdf [--output-dir output]

Loads environment variables via the typed `Settings` object, extracts text
from the given PDF, runs the LangGraph multi-agent pipeline, prints a
progress log, and writes the final research brief (Markdown + JSON) to disk.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pdf_reader import PDFReadError, extract_text_from_pdf
from state import ResearchState
from utils import ensure_dir, get_logger, get_settings, render_markdown_report
from workflow import build_graph

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AI-Powered Research Paper Analyzer (LangGraph multi-agent pipeline)"
    )
    parser.add_argument("pdf_path", help="Path to the research paper PDF file.")
    parser.add_argument(
        "--output-dir",
        default="output",
        help="Directory to write the generated research brief (default: ./output)",
    )
    return parser.parse_args()


def run_pipeline(pdf_path: str) -> ResearchState:
    """Run the full LangGraph pipeline for a given PDF and return final state."""
    logger.info("Reading PDF: %s", pdf_path)
    raw_text = extract_text_from_pdf(pdf_path)

    graph = build_graph()
    initial_state = ResearchState(pdf_path=pdf_path, raw_text=raw_text)

    logger.info("Invoking LangGraph pipeline...")
    result_dict = graph.invoke(initial_state, config={"recursion_limit": 50})
    final_state = ResearchState.model_validate(result_dict)
    return final_state


def main() -> int:
    args = parse_args()
    settings = get_settings()

    if not settings.has_api_key:
        logger.error(
            "OPENAI_API_KEY is not set. Copy .env.example to .env and add your key."
        )
        return 1

    try:
        final_state = run_pipeline(args.pdf_path)
    except PDFReadError as exc:
        logger.error("PDF processing error: %s", exc)
        return 1
    except Exception as exc:  # noqa: BLE001
        logger.error("Pipeline failed with an unexpected error: %s", exc)
        return 1

    if final_state.errors:
        logger.warning("Pipeline completed with %d non-fatal error(s):", len(final_state.errors))
        for err in final_state.errors:
            logger.warning("  - %s", err)

    if not final_state.final_brief:
        logger.error("Pipeline did not produce a final research brief.")
        return 1

    out_dir = ensure_dir(args.output_dir)
    base_name = Path(args.pdf_path).stem

    md_path = out_dir / f"{base_name}_brief.md"
    json_path = out_dir / f"{base_name}_brief.json"

    md_path.write_text(render_markdown_report(final_state.final_brief), encoding="utf-8")
    json_path.write_text(
        json.dumps(final_state.final_brief.model_dump(), indent=2, default=str),
        encoding="utf-8",
    )

    logger.info("Research brief written to: %s", md_path)
    logger.info("Structured JSON written to: %s", json_path)
    logger.info(
        "Average review score: %.2f/10", final_state.final_brief.average_review_score
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
