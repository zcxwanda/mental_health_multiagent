#!/usr/bin/env python3
"""Run a resumable matrix of DSM5AgentFlow conversations."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


DEFAULT_SUBCATEGORIES = [
    "vague_minimal_information",
    "silence_nonresponse",
    "topic_shift_inattention",
    "irrelevant_verbosity",
    "reframing_minimization",
    "externalization_blaming",
    "denial_dismissal",
    "challenging_assessment_or_intent",
    "dismissive_hostile_criticism",
    "topic_blocking_conditional_engagement",
    "agenda_redirection",
    "demanding_immediate_diagnosis",
]


def read_condition_counts(logs_dir):
    counts = {}
    logs_path = Path(logs_dir)
    if not logs_path.exists():
        return counts

    for path in logs_path.glob("chat_*.json"):
        try:
            with path.open() as f:
                data = json.load(f)
        except Exception:
            continue

        metadata = data.get("metadata", {})
        profile = metadata.get("patient_profile") or data.get("patient_profile")
        subcategory = metadata.get("resistance_subcategory") or "cooperative"
        intensity = metadata.get("resistance_intensity") or "baseline"

        if not profile:
            continue

        key = (profile, subcategory, intensity)
        counts[key] = counts.get(key, 0) + 1

    return counts


def build_command(args, profile, subcategory, intensity):
    command = [
        sys.executable,
        "main.py",
        "--patient_profile",
        profile,
        "--assistant_provider",
        args.assistant_provider,
        "--assistant_model",
        args.assistant_model,
        "--patient_provider",
        args.patient_provider,
        "--patient_model",
        args.patient_model,
        "--disable-rag-evaluation",
        "--logs-dir",
        args.logs_dir,
    ]

    if subcategory != "cooperative":
        command.extend(
            [
                "--resistance_subcategory",
                subcategory,
                "--resistance_intensity",
                intensity,
            ]
        )

    return command


def main():
    parser = argparse.ArgumentParser(
        description="Run a resumable matrix of conversation-generation jobs."
    )
    parser.add_argument("--profiles", nargs="+", required=True)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--intensity", default="medium")
    parser.add_argument("--logs-dir", required=True)
    parser.add_argument(
        "--subcategories", nargs="+", default=DEFAULT_SUBCATEGORIES
    )
    parser.add_argument("--include-baseline", action="store_true")
    parser.add_argument("--assistant-provider", default="gemini")
    parser.add_argument("--assistant-model", default="gemini-2.5-flash")
    parser.add_argument("--patient-provider", default="gemini")
    parser.add_argument("--patient-model", default="gemini-2.5-flash")
    parser.add_argument("--timeout-minutes", type=float, default=15)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    Path(args.logs_dir).mkdir(parents=True, exist_ok=True)

    conditions = []
    for profile in args.profiles:
        if args.include_baseline:
            conditions.append((profile, "cooperative", "baseline"))
        for subcategory in args.subcategories:
            conditions.append((profile, subcategory, args.intensity))

    counts = read_condition_counts(args.logs_dir)
    planned_jobs = []
    for profile, subcategory, intensity in conditions:
        existing = counts.get((profile, subcategory, intensity), 0)
        missing = max(args.runs - existing, 0)
        for _ in range(missing):
            planned_jobs.append((profile, subcategory, intensity))

    print(f"Logs dir: {args.logs_dir}")
    print(f"Conditions: {len(conditions)}")
    print(f"Target runs per condition: {args.runs}")
    print(f"Jobs still needed: {len(planned_jobs)}")

    if not planned_jobs:
        print("Nothing to run. All requested conditions already have enough logs.")
        return 0

    if args.dry_run:
        for i, job in enumerate(planned_jobs, 1):
            print(f"{i:03d}. profile={job[0]} subcategory={job[1]} intensity={job[2]}")
        return 0

    timeout_seconds = int(args.timeout_minutes * 60)

    for i, (profile, subcategory, intensity) in enumerate(planned_jobs, 1):
        print("=" * 78, flush=True)
        print(
            f"JOB {i}/{len(planned_jobs)} | "
            f"profile={profile} | subcategory={subcategory} | intensity={intensity}",
            flush=True,
        )
        print("=" * 78, flush=True)

        command = build_command(args, profile, subcategory, intensity)
        try:
            subprocess.run(command, check=True, timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            print(
                f"\nTIMEOUT after {args.timeout_minutes} minutes: "
                f"profile={profile}, subcategory={subcategory}, intensity={intensity}",
                file=sys.stderr,
            )
            print("Re-run this same command to resume from the missing job.", file=sys.stderr)
            return 2
        except subprocess.CalledProcessError as exc:
            print(
                f"\nFAILED with exit code {exc.returncode}: "
                f"profile={profile}, subcategory={subcategory}, intensity={intensity}",
                file=sys.stderr,
            )
            print("Re-run this same command to resume after fixing the issue.", file=sys.stderr)
            return exc.returncode or 1

        counts = read_condition_counts(args.logs_dir)
        current = counts.get((profile, subcategory, intensity), 0)
        print(
            f"DONE | profile={profile} | subcategory={subcategory} | "
            f"intensity={intensity} | count now {current}/{args.runs}",
            flush=True,
        )

    print("All requested jobs completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
