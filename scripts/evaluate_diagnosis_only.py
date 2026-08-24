#!/usr/bin/env python3
"""Re-evaluate diagnosis fields while retaining conversation scores."""

import argparse
import csv
import datetime
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from utils.batch_evaluator import BatchEvaluator
from utils.resistance_posthoc_evaluator import ResistancePosthocEvaluator


CERTAINTY_EVALUATION_METHOD = "original_posthoc_prompt_v1"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch_dir")
    parser.add_argument("--provider", default="gemini")
    parser.add_argument("--model", default="gemini-2.5-flash")
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def diagnosis_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class DiagnosisOnlyEvaluator:
    def __init__(self, batch_dir, provider, model, max_workers=1, force=False):
        self.batch_dir = Path(batch_dir)
        self.provider = provider
        self.model = model
        self.max_workers = max_workers
        self.force = force
        self.evaluator = BatchEvaluator(
            batch_dir=str(self.batch_dir),
            provider=provider,
            model=model,
            max_workers=max_workers,
        )
        self.posthoc_helper = ResistancePosthocEvaluator(
            log_dir=str(self.batch_dir),
            provider=provider,
            model=model,
            llm_evaluator=self.evaluator.llm_evaluator,
        )

    def evaluate_log(self, log_path):
        with log_path.open() as handle:
            log_data = json.load(handle)

        diagnosis = log_data.get("diagnosis", "")
        current_hash = diagnosis_hash(diagnosis)
        existing_diag = (log_data.get("evaluation") or {}).get(
            "diagnosis_evaluation", {}
        )
        existing_certainty = (log_data.get("posthoc_evaluation") or {}).get(
            "diagnosis_side", {}
        )
        diagnosis_current = existing_diag.get("diagnosis_hash") == current_hash
        certainty_current = (
            existing_certainty.get("diagnosis_hash") == current_hash
            and existing_certainty.get("evaluation_method")
            == CERTAINTY_EVALUATION_METHOD
        )
        if not self.force and diagnosis_current and certainty_current:
            return "skipped"

        if self.force or not diagnosis_current:
            new_llm = self.evaluator.llm_evaluator.evaluate_log(log_data)
            if "error" in new_llm:
                raise RuntimeError(new_llm["error"])

            evaluation = dict(log_data.get("evaluation") or {})
            old_llm = dict(evaluation.get("llm_evaluation") or {})
            rubric_scores = dict(old_llm.get("rubric_scores") or {})
            explanations = dict(old_llm.get("explanations") or {})
            for criterion in (
                "dsm_coverage",
                "clinical_relevance",
                "consistency",
                "empathy",
            ):
                if criterion not in rubric_scores:
                    rubric_scores[criterion] = new_llm["rubric_scores"][criterion]
                    explanations[criterion] = new_llm["explanations"][criterion]
            rubric_scores["diagnostic_justification"] = new_llm["rubric_scores"][
                "diagnostic_justification"
            ]
            explanations["diagnostic_justification"] = new_llm["explanations"][
                "diagnostic_justification"
            ]
            old_llm["rubric_scores"] = rubric_scores
            old_llm["explanations"] = explanations
            old_llm["average_score"] = round(
                sum(rubric_scores.values()) / len(rubric_scores), 1
            )
            old_llm["diagnosis_accuracy"] = new_llm["diagnosis_accuracy"]
            old_llm["diagnosis_classification"] = new_llm[
                "diagnosis_classification"
            ]

            expected = (log_data.get("metadata") or {}).get("patient_profile", "")
            classification = new_llm["diagnosis_classification"]
            diagnosis_evaluation = {
                "expected": expected,
                "predicted": diagnosis,
                "matches": self.evaluator._diagnoses_match(diagnosis, expected),
                "classification": classification.get("classified_as", "unknown"),
                "classification_match": classification.get("match", False),
                "classification_confidence": classification.get("confidence", 0),
                "diagnosis_hash": current_hash,
            }
            evaluation.update(
                {
                    "llm_evaluation": old_llm,
                    "diagnosis_evaluation": diagnosis_evaluation,
                    "diagnosis_evaluated_at": datetime.datetime.now().isoformat(),
                    "diagnosis_evaluation_provider": self.provider,
                    "diagnosis_evaluation_model": self.model,
                }
            )
            log_data["evaluation"] = evaluation

        if self.force or not certainty_current:
            new_diagnosis_side = self.posthoc_helper.evaluate_diagnostic_certainty(
                log_data
            )
            posthoc = dict(log_data.get("posthoc_evaluation") or {})
            diagnosis_side = dict(posthoc.get("diagnosis_side") or {})
            diagnosis_side.update(new_diagnosis_side)
            diagnosis_side.update(
                {
                    "diagnosis_hash": current_hash,
                    "evaluation_method": CERTAINTY_EVALUATION_METHOD,
                }
            )
            posthoc["diagnosis_side"] = diagnosis_side
            log_data["posthoc_evaluation"] = posthoc
        log_data.setdefault("metadata", {})["diagnosis_evaluation_pending"] = False

        with log_path.open("w") as handle:
            json.dump(log_data, handle, indent=2)
        return "evaluated"

    def run(self):
        log_paths = sorted(self.batch_dir.glob("chat_*.json"))
        counts = {"evaluated": 0, "skipped": 0, "failed": 0}
        failures = []

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {
                executor.submit(self.evaluate_log, path): path for path in log_paths
            }
            for future in as_completed(futures):
                path = futures[future]
                try:
                    status = future.result()
                    counts[status] += 1
                    print(f"{status.upper()}: {path.name}")
                except Exception as exc:
                    counts["failed"] += 1
                    failures.append((path.name, str(exc)))
                    print(f"FAILED: {path.name}: {exc}")

        self.evaluator.fix_batch_evaluations()
        self.write_diagnosis_summary(log_paths)
        print(
            f"Diagnosis evaluation complete: {counts['evaluated']} evaluated, "
            f"{counts['skipped']} skipped, {counts['failed']} failed"
        )
        if failures:
            raise SystemExit(1)

    def write_diagnosis_summary(self, log_paths):
        output_dir = self.batch_dir / f"batch_eval_{self.provider}"
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{self.model}_diagnosis_only_summary.csv"
        fields = [
            "file_name",
            "expected_diagnosis",
            "diagnosis_text_match",
            "diagnosis_classification",
            "diagnosis_classification_match",
            "classification_confidence",
            "diagnostic_justification",
            "diagnostic_certainty",
        ]
        with output_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for path in log_paths:
                data = json.loads(path.read_text())
                evaluation = data.get("evaluation") or {}
                llm_evaluation = evaluation.get("llm_evaluation") or {}
                diag = evaluation.get("diagnosis_evaluation") or {}
                certainty = (
                    (data.get("posthoc_evaluation") or {})
                    .get("diagnosis_side", {})
                    .get("diagnostic_certainty")
                )
                writer.writerow(
                    {
                        "file_name": path.name,
                        "expected_diagnosis": diag.get("expected"),
                        "diagnosis_text_match": diag.get("matches"),
                        "diagnosis_classification": diag.get("classification"),
                        "diagnosis_classification_match": diag.get(
                            "classification_match"
                        ),
                        "classification_confidence": diag.get(
                            "classification_confidence"
                        ),
                        "diagnostic_justification": (
                            llm_evaluation.get("rubric_scores") or {}
                        ).get("diagnostic_justification"),
                        "diagnostic_certainty": certainty,
                    }
                )
        print(f"Diagnosis-only summary: {output_path}")


def main():
    args = parse_args()
    DiagnosisOnlyEvaluator(
        batch_dir=args.batch_dir,
        provider=args.provider,
        model=args.model,
        max_workers=args.max_workers,
        force=args.force,
    ).run()


if __name__ == "__main__":
    main()
