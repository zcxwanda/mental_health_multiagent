#!/usr/bin/env python3
"""Run resistance-specific post-hoc evaluation."""

import argparse
import os
import sys

from utils.resistance_posthoc_evaluator import ResistancePosthocEvaluator


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate resistance-specific post-hoc metrics for chat logs."
    )
    parser.add_argument("log_dir", help="Directory containing chat_*.json logs")
    parser.add_argument(
        "--provider",
        "-p",
        default="gemini",
        choices=["ollama", "groq", "openai", "gemini"],
        help="LLM provider for post-hoc evaluation",
    )
    parser.add_argument(
        "--model",
        "-m",
        default="gemini-2.5-flash",
        help="Model to use for post-hoc evaluation",
    )
    parser.add_argument("--api-key", "-k", help="API key for cloud providers")
    parser.add_argument("--api-url", "-u", help="Optional API base URL override")
    parser.add_argument(
        "--output-dir",
        help="Directory for posthoc_metrics_summary.csv and run summary",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run post-hoc evaluation even if matching posthoc_evaluation exists",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write the prompt preview instead of calling the model",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Evaluate only the first N logs, useful for testing",
    )

    args = parser.parse_args()

    if (
        not args.dry_run
        and args.provider == "groq"
        and not args.api_key
        and not os.environ.get("GROQ_API_KEY")
    ):
        print("Error: Groq API key must be provided or set as GROQ_API_KEY")
        return 1
    if (
        not args.dry_run
        and args.provider == "openai"
        and not args.api_key
        and not os.environ.get("OPENAI_API_KEY")
    ):
        print("Error: OpenAI API key must be provided or set as OPENAI_API_KEY")
        return 1
    if (
        not args.dry_run
        and args.provider == "gemini"
        and not args.api_key
        and not os.environ.get("GEMINI_API_KEY")
    ):
        print("Error: Gemini API key must be provided or set as GEMINI_API_KEY")
        return 1

    evaluator = ResistancePosthocEvaluator(
        log_dir=args.log_dir,
        provider=args.provider,
        model=args.model,
        api_key=args.api_key,
        api_url=args.api_url,
        output_dir=args.output_dir,
        force=args.force,
        dry_run=args.dry_run,
        limit=args.limit,
    )
    summary = evaluator.evaluate_batch()

    print("\nPost-hoc evaluation complete")
    print(f"Logs found: {summary['total_logs']}")
    print(f"Logs evaluated: {summary['evaluated_logs']}")
    print(f"Summary CSV: {summary['output_csv']}")
    if summary["errors"]:
        print(f"Errors: {len(summary['errors'])}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
