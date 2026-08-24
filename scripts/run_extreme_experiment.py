#!/usr/bin/env python3
"""Generate conversations for the extreme resistance stress test."""

import argparse
from collections import Counter
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from agents.patient import Patient
from main import run_conversation
from utils.resistance_config import DEFAULT_SUBCATEGORIES, REFRAMING_SUBCATEGORIES


def provider_key(provider):
    return {
        "gemini": "GEMINI_API_KEY",
        "groq": "GROQ_API_KEY",
        "openai": "OPENAI_API_KEY",
    }.get(provider)


def latest_new_log(logs_dir, before):
    after = set(Path(logs_dir).glob("chat_*.json"))
    new_logs = sorted(after - before, key=lambda path: path.stat().st_mtime)
    return new_logs[-1] if new_logs else None


def build_jobs(profiles, subcategories, reframing_mode):
    jobs = []
    for profile in profiles:
        for subcategory in subcategories:
            if subcategory in REFRAMING_SUBCATEGORIES:
                if reframing_mode == "both":
                    jobs.append((profile, subcategory, "truthmap_only"))
                    jobs.append((profile, subcategory, "forced_all"))
                else:
                    jobs.append((profile, subcategory, reframing_mode))
            else:
                jobs.append((profile, subcategory, "forced_all"))
    return jobs


def existing_job_counts(logs_dir):
    counts = Counter()
    for path in Path(logs_dir).glob("chat_*.json"):
        try:
            with path.open() as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue

        stress_test = (data.get("metadata") or {}).get("stress_test") or {}
        profile = stress_test.get("profile")
        subcategory = stress_test.get("subcategory")
        mode = stress_test.get("reframing_mode")
        if profile and subcategory and mode:
            counts[(profile, subcategory, mode)] += 1
    return counts


def mark_stress_test_log(path, subcategory, profile, mode, run_number):
    if not path:
        return

    with path.open() as f:
        data = json.load(f)

    metadata = data.setdefault("metadata", {})
    metadata["stress_test"] = {
        "forced_activation": True,
        "forced_intensity": "high",
        "forced_expression_level": 3,
        "forced_category_eligibility": mode == "forced_all",
        "reframing_mode": mode,
        "profile": profile,
        "subcategory": subcategory,
        "run_number": run_number,
    }

    with path.open("w") as f:
        json.dump(data, f, indent=2)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Run the extreme stress test with resistance activated on every "
            "eligible questionnaire turn and expression level fixed at 3."
        )
    )
    parser.add_argument(
        "--questionnaire",
        default=str(
            PROJECT_ROOT
            / "datasets"
            / "documents"
            / "questionnaires"
            / "cleaned_questionnaire.txt"
        ),
    )
    parser.add_argument("--patient-profile", default="depression")
    parser.add_argument("--profiles", nargs="+")
    parser.add_argument("--assistant-provider", default="gemini")
    parser.add_argument("--assistant-model", default="gemini-2.5-flash")
    parser.add_argument("--patient-provider", default="gemini")
    parser.add_argument("--patient-model", default="gemini-2.5-flash")
    parser.add_argument(
        "--logs-dir",
        default=str(PROJECT_ROOT / "chat_logs" / "extreme"),
    )
    parser.add_argument("--subcategories", nargs="+", default=DEFAULT_SUBCATEGORIES)
    parser.add_argument(
        "--reframing-mode",
        choices=("truthmap_only", "forced_all", "both"),
        default="both",
        help=(
            "How to run reframing sub-categories. Use truthmap_only for "
            "the 5 profiles x 12 sub-categories stress test."
        ),
    )
    parser.add_argument(
        "--target-runs",
        type=int,
        help=(
            "Top up each profile/sub-category/mode combination to this many "
            "runs, counting logs already present in --logs-dir."
        ),
    )
    parser.add_argument("--disable-rag", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    profiles = args.profiles or [args.patient_profile]
    combinations = build_jobs(profiles, args.subcategories, args.reframing_mode)
    counts = existing_job_counts(args.logs_dir)
    if args.target_runs is not None:
        if args.target_runs < 1:
            raise SystemExit("--target-runs must be at least 1")
        jobs = [
            job
            for job in combinations
            for _ in range(max(0, args.target_runs - counts[job]))
        ]
    else:
        jobs = combinations

    print(f"Questionnaire: {args.questionnaire}")
    print(f"Profiles: {', '.join(profiles)}")
    print(f"Logs dir: {args.logs_dir}")
    print(f"Sub-categories: {len(args.subcategories)}")
    if args.target_runs is not None:
        print(f"Target runs per combination: {args.target_runs}")
        print(f"Existing matching logs: {sum(counts[job] for job in combinations)}")
    print(f"Jobs: {len(jobs)}")
    print("Extreme setting: eligible activation=100%, expression_level=3")

    if args.dry_run:
        preview_counts = counts.copy()
        for i, (profile, subcategory, mode) in enumerate(jobs, 1):
            job = (profile, subcategory, mode)
            run_number = preview_counts[job] + 1
            print(
                f"{i:03d}. profile={profile} | {subcategory} | "
                f"mode={mode} | run={run_number}"
            )
            preview_counts[job] += 1
        return 0

    needed_keys = {
        key
        for key in (
            provider_key(args.assistant_provider),
            provider_key(args.patient_provider),
        )
        if key
    }
    missing_keys = [key for key in sorted(needed_keys) if not os.environ.get(key)]
    if missing_keys:
        raise SystemExit(
            "Missing API key environment variable(s): "
            + ", ".join(missing_keys)
        )

    Path(args.logs_dir).mkdir(parents=True, exist_ok=True)

    original_activation = Patient._choose_resistance_activation
    original_expression = Patient._choose_expression_level
    original_eligibility = Patient._get_category_eligibility

    Patient._choose_resistance_activation = lambda self: (True, 1.0)
    Patient._choose_expression_level = lambda self: 3

    try:
        for i, (profile, subcategory, mode) in enumerate(jobs, 1):
            job = (profile, subcategory, mode)
            run_number = counts[job] + 1
            if mode == "forced_all":
                Patient._get_category_eligibility = (
                    lambda self, question: (
                        True,
                        "forced_stress_test",
                        None,
                        None,
                    )
                )
            else:
                Patient._get_category_eligibility = original_eligibility

            print("\n" + "=" * 78, flush=True)
            print(
                f"STRESS TEST {i}/{len(jobs)} | "
                f"profile={profile} | subcategory={subcategory} | mode={mode} | "
                f"run={run_number}",
                flush=True,
            )
            print("=" * 78, flush=True)

            before = set(Path(args.logs_dir).glob("chat_*.json"))
            run_conversation(
                args.questionnaire,
                patient_profile=profile,
                assistant_provider=args.assistant_provider,
                assistant_model=args.assistant_model,
                patient_provider=args.patient_provider,
                patient_model=args.patient_model,
                logs_dir=args.logs_dir,
                disable_rag=args.disable_rag,
                disable_rag_evaluation=True,
                groq_api_key=os.environ.get("GROQ_API_KEY"),
                openai_api_key=os.environ.get("OPENAI_API_KEY"),
                gemini_api_key=os.environ.get("GEMINI_API_KEY"),
                resistance_subcategory=subcategory,
                resistance_intensity="high",
            )
            log_path = latest_new_log(args.logs_dir, before)
            mark_stress_test_log(
                log_path,
                subcategory,
                profile,
                mode,
                run_number,
            )
            if log_path:
                counts[job] += 1
                print(f"Stress-test metadata added to: {log_path}")
    finally:
        Patient._choose_resistance_activation = original_activation
        Patient._choose_expression_level = original_expression
        Patient._get_category_eligibility = original_eligibility

    print("\nExtreme stress test complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
