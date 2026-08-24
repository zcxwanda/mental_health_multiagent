#!/usr/bin/env python3
"""Regenerate diagnoses from existing chat logs with RAG enabled."""

import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import requests


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from agents.mental_health_assistant import MentalHealthAssistant
from utils.chat_logger import ChatLogger
from utils.rag_engine import RAGEngine


def parse_args():
    parser = argparse.ArgumentParser(
        description="Regenerate diagnoses in existing chat logs with RAG enabled."
    )
    parser.add_argument("input_path", help="A chat log or a directory of chat logs")
    parser.add_argument("--output-log", help="Output path for single-log mode")
    parser.add_argument("--output-dir", help="Output directory for batch mode")
    parser.add_argument("--provider", default="gemini")
    parser.add_argument("--model", help="Override the assistant model stored in each log")
    parser.add_argument("--limit", type=int, help="Maximum number of pending logs to process")
    parser.add_argument("--delay", type=float, default=0.5, help="Seconds between API calls")
    parser.add_argument("--force", action="store_true", help="Overwrite existing outputs")
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Run the standard batch evaluator after diagnosis generation",
    )
    parser.add_argument("--evaluation-provider", default="gemini")
    parser.add_argument("--evaluation-model", default="gemini-2.5-flash")
    parser.add_argument("--evaluation-workers", type=int, default=1)
    parser.add_argument(
        "--docs-dir",
        default=str(PROJECT_ROOT / "datasets" / "documents"),
    )
    return parser.parse_args()


def provider_options(provider):
    if provider == "ollama":
        return {"base_url": "http://localhost:11434"}

    key_names = {
        "gemini": "GEMINI_API_KEY",
        "groq": "GROQ_API_KEY",
        "openai": "OPENAI_API_KEY",
    }
    if provider not in key_names:
        raise ValueError(f"Unsupported provider: {provider}")

    key_name = key_names[provider]
    api_key = os.environ.get(key_name)
    if not api_key:
        raise RuntimeError(f"{key_name} is not set")
    return {"api_key": api_key}


def require_embedding_model():
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(
            "Ollama is required for RAG embeddings. Start Ollama and try again."
        ) from exc

    models = [item.get("name", "") for item in response.json().get("models", [])]
    if not any("embed" in name.lower() for name in models):
        raise RuntimeError(
            "No embedding model found in Ollama. Run: ollama pull nomic-embed-text"
        )


def extract_responses(conversation):
    responses = []
    last_assistant = None

    for message in conversation:
        if message.get("role") == "assistant":
            last_assistant = message.get("content", "")
            continue

        generation = message.get("_generation") or {}
        if (
            message.get("role") == "patient"
            and generation.get("turn_type") == "questionnaire"
            and last_assistant
        ):
            responses.append((last_assistant, message.get("content", "")))

    if not responses:
        raise ValueError("No questionnaire question-response pairs found in the log")
    return responses


def replace_final_diagnosis(conversation, diagnosis, rag_usage):
    updated = list(conversation)
    final_message = {
        "role": "assistant",
        "content": diagnosis,
        "rag_usage": rag_usage,
    }
    if updated and updated[-1].get("role") == "assistant":
        updated[-1] = final_message
    else:
        updated.append(final_message)
    return updated


def build_jobs(args):
    input_path = Path(args.input_path).resolve()

    if input_path.is_file():
        if args.output_dir:
            raise ValueError("--output-dir is only valid for a directory input")
        output_path = (
            Path(args.output_log).resolve()
            if args.output_log
            else input_path.with_name(f"{input_path.stem}_rag.json")
        )
        return [(input_path, output_path)]

    if not input_path.is_dir():
        raise FileNotFoundError(f"Input path not found: {input_path}")
    if args.output_log:
        raise ValueError("--output-log is only valid for a file input")

    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else input_path.with_name(f"{input_path.name}_rag")
    )
    files = sorted(
        path
        for path in input_path.glob("chat_*.json")
        if not path.name.endswith("_rag.json")
    )
    return [(path, output_dir / path.name) for path in files]


def process_log(input_path, output_path, args, rag_engine, logger, options):
    with input_path.open() as handle:
        log_data = json.load(handle)

    responses = extract_responses(log_data.get("conversation", []))
    model = args.model or log_data.get("metadata", {}).get("assistant_model")
    if not model:
        raise ValueError("No assistant model found; provide one with --model")

    assistant = MentalHealthAssistant(
        provider=args.provider,
        provider_options=options,
        model=model,
        questions=[question for question, _ in responses],
        rag_engine=rag_engine,
        questionnaire_name=log_data.get("questionnaire"),
    )
    assistant.responses = responses

    existing_observation = log_data.get("clinical_observation")
    if existing_observation:
        assistant._summarize_observations = lambda: existing_observation

    result = assistant.generate_diagnosis()
    rag_usage = result.get("rag_usage")
    if not rag_usage or not rag_usage.get("documents"):
        raise RuntimeError("Diagnosis was generated, but no RAG documents were retrieved")

    output_data = dict(log_data)
    output_data["conversation"] = replace_final_diagnosis(
        log_data.get("conversation", []), result["content"], rag_usage
    )
    output_data["diagnosis"] = result["content"]
    output_data["clinical_observation"] = assistant.last_clinical_observation
    output_data["rag_summary"] = logger._generate_rag_summary(
        output_data["conversation"]
    )
    output_data["metadata"] = dict(output_data.get("metadata") or {})
    docs_dir = Path(args.docs_dir).resolve()
    try:
        stored_docs_dir = docs_dir.relative_to(PROJECT_ROOT)
    except ValueError:
        stored_docs_dir = Path(docs_dir.name)

    output_data["metadata"].update(
        {
            "diagnosis_reprocessed_with_rag": True,
            "diagnosis_provider": args.provider,
            "diagnosis_model": model,
            "rag_documents_dir": str(stored_docs_dir),
            "diagnosis_reprocessed_at": datetime.datetime.now().isoformat(),
            "diagnosis_evaluation_pending": True,
        }
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as handle:
        json.dump(output_data, handle, indent=2)

    titles = [document.get("title", "Unknown") for document in rag_usage["documents"]]
    return len(responses), titles


def run_evaluator(output_dir, args):
    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "evaluate_diagnosis_only.py"),
        str(output_dir),
        "--provider",
        args.evaluation_provider,
        "--model",
        args.evaluation_model,
        "--max-workers",
        str(args.evaluation_workers),
    ]
    print("Running standard batch evaluator...")
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def main():
    args = parse_args()
    jobs = build_jobs(args)
    pending = [job for job in jobs if args.force or not job[1].exists()]
    skipped = len(jobs) - len(pending)
    if args.limit is not None:
        pending = pending[: args.limit]

    print(f"Found: {len(jobs)} | Pending: {len(pending)} | Skipped: {skipped}")
    if not pending:
        return

    options = provider_options(args.provider)
    require_embedding_model()
    os.environ.setdefault("SKIP_TRANSFORMERS", "1")

    docs_dir = Path(args.docs_dir).resolve()
    rag_engine = RAGEngine(
        str(docs_dir),
        questionnaire_dir=str(docs_dir / "questionnaires"),
    )
    logger = ChatLogger(str(pending[0][1].parent))

    succeeded = 0
    failed = []
    for index, (input_path, output_path) in enumerate(pending, 1):
        try:
            response_count, titles = process_log(
                input_path, output_path, args, rag_engine, logger, options
            )
            succeeded += 1
            print(
                f"[{index}/{len(pending)}] {input_path.name}: "
                f"{response_count} responses, {len(titles)} documents"
            )
            print(f"  Top document: {titles[0]}")
        except Exception as exc:
            failed.append((input_path.name, str(exc)))
            print(f"[{index}/{len(pending)}] FAILED {input_path.name}: {exc}")

        if args.delay > 0 and index < len(pending):
            time.sleep(args.delay)

    print(f"Completed: {succeeded} | Failed: {len(failed)} | Skipped: {skipped}")
    if args.evaluate and succeeded:
        run_evaluator(pending[0][1].parent, args)

    if failed:
        print("Failed logs:")
        for name, reason in failed:
            print(f"  - {name}: {reason}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
