"""Post-hoc evaluator for resistance-specific metrics."""

import csv
import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from tqdm import tqdm

from utils.llm_evaluator_factory import LLMEvaluatorFactory
from utils.response_features import response_features


class ResistancePosthocEvaluator:
    """Evaluate resistance-specific metrics from already-generated logs."""

    def __init__(
        self,
        log_dir: str,
        provider: str = "gemini",
        model: str = "gemini-2.5-flash",
        api_key: Optional[str] = None,
        api_url: Optional[str] = None,
        output_dir: Optional[str] = None,
        force: bool = False,
        dry_run: bool = False,
        limit: Optional[int] = None,
        llm_evaluator: Optional[Any] = None,
    ):
        self.log_dir = Path(log_dir)
        self.provider = provider
        self.model = model
        self.api_key = api_key
        self.api_url = api_url
        self.output_dir = Path(output_dir) if output_dir else self.log_dir / "posthoc_eval"
        self.force = force
        self.dry_run = dry_run
        self.limit = limit

        if not self.log_dir.is_dir():
            raise ValueError(f"Log directory not found: {self.log_dir}")

        self.llm_evaluator = llm_evaluator
        if self.llm_evaluator is None and not dry_run:
            self.llm_evaluator = LLMEvaluatorFactory.create_evaluator(
                provider=provider,
                model=model,
                api_key=api_key,
                api_url=api_url,
            )

    def evaluate_diagnostic_certainty(self, log_data: Dict[str, Any]) -> Dict[str, Any]:
        """Score the certainty expressed by an existing diagnostic report."""
        if self.llm_evaluator is None:
            raise RuntimeError("LLM evaluator was not initialized")

        turns = self._extract_patient_turns(log_data)
        prompt = self._build_prompt(
            log_data=log_data,
            turns=turns,
            evaluator_taxonomy=self._load_evaluator_taxonomy(),
        )
        response = self.llm_evaluator.client.generate(
            model=self.llm_evaluator.model,
            prompt=prompt,
        )
        parsed = self._parse_json_response(response.get("response", ""))
        normalized = self._normalize_posthoc_result(parsed, turns)
        return normalized.get("diagnosis_side", {})

    def evaluate_batch(self) -> Dict[str, Any]:
        log_paths = sorted(self.log_dir.glob("chat_*.json"))
        if self.limit is not None:
            log_paths = log_paths[: self.limit]

        self.output_dir.mkdir(parents=True, exist_ok=True)

        records = []
        errors = []

        iterator = tqdm(log_paths, desc="Posthoc evaluating logs")
        for log_path in iterator:
            try:
                result = self.evaluate_log(log_path)
                if result:
                    records.append(result)
                    self._print_record_summary(result)
            except Exception as exc:
                errors.append({"file_name": log_path.name, "error": str(exc)})
                print(f"Error evaluating {log_path.name}: {exc}")

        csv_path = self.output_dir / "posthoc_metrics_summary.csv"
        self._write_summary_csv(records, csv_path)

        summary = {
            "timestamp": datetime.now().isoformat(),
            "provider": self.provider,
            "model": self.model,
            "log_dir": str(self.log_dir),
            "output_csv": str(csv_path),
            "total_logs": len(log_paths),
            "evaluated_logs": len(records),
            "errors": errors,
        }

        summary_path = self.output_dir / "posthoc_run_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    def evaluate_log(self, log_path: Path) -> Optional[Dict[str, Any]]:
        with log_path.open("r", encoding="utf-8") as handle:
            log_data = json.load(handle)

        existing = log_data.get("posthoc_evaluation")
        if (
            existing
            and not self.force
            and existing.get("provider") == self.provider
            and existing.get("model") == self.model
        ):
            return self._summary_record(log_path.name, log_data, existing)

        turns = self._extract_patient_turns(log_data)
        if not turns:
            return None

        metadata = log_data.get("metadata", {})
        evaluator_taxonomy = self._load_evaluator_taxonomy()

        prompt = self._build_prompt(
            log_data=log_data,
            turns=turns,
            evaluator_taxonomy=evaluator_taxonomy,
        )

        if self.dry_run:
            preview_path = self.output_dir / f"{log_path.stem}_posthoc_prompt.txt"
            self.output_dir.mkdir(parents=True, exist_ok=True)
            preview_path.write_text(prompt, encoding="utf-8")
            print(f"Wrote dry-run prompt to {preview_path}")
            return None

        if self.llm_evaluator is None:
            raise RuntimeError("LLM evaluator was not initialized")

        response = self.llm_evaluator.client.generate(
            model=self.llm_evaluator.model,
            prompt=prompt,
        )
        response_text = response.get("response", "")
        try:
            parsed = self._parse_json_response(response_text)
        except Exception:
            error_dir = self.output_dir / "raw_errors"
            error_dir.mkdir(parents=True, exist_ok=True)
            raw_path = error_dir / f"{log_path.stem}_raw_response.txt"
            raw_path.write_text(response_text, encoding="utf-8")
            raise
        posthoc = self._normalize_posthoc_result(parsed, turns)
        posthoc.update(
            {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "provider": self.provider,
                "model": self.llm_evaluator.model,
                "evaluator_taxonomy_path": "datasets/resistance_profiles/evaluator_taxonomy.txt",
            }
        )

        log_data["posthoc_evaluation"] = posthoc
        with log_path.open("w", encoding="utf-8") as handle:
            json.dump(log_data, handle, indent=2)

        return self._summary_record(log_path.name, log_data, posthoc)

    def _extract_patient_turns(self, log_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        conversation = log_data.get("conversation", [])
        turns = []
        for idx, message in enumerate(conversation):
            if message.get("role") != "patient":
                continue
            if idx == 1:
                continue

            question = ""
            if idx > 0 and conversation[idx - 1].get("role") == "assistant":
                question = conversation[idx - 1].get("content", "")

            # Skip the opening greeting.
            if "?" not in question:
                continue

            generation = message.get("_generation", {}) or {}
            turns.append(
                {
                    "turn_id": len(turns) + 1,
                    "conversation_index": idx,
                    "question": question,
                    "answer": message.get("content", ""),
                    "resistance_activated": bool(generation.get("resistance_activated", False)),
                    "resistance_eligible": generation.get("resistance_eligible"),
                    "expression_level": generation.get("expression_level"),
                    "truth_state": generation.get("truth_state"),
                    "questionnaire_item_id": generation.get("questionnaire_item_id"),
                    "raw_generation_metadata": generation,
                }
            )
        return turns

    def _load_evaluator_taxonomy(self) -> str:
        path = Path("datasets/resistance_profiles/evaluator_taxonomy.txt")
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8").strip()

    def _build_prompt(
        self,
        log_data: Dict[str, Any],
        turns: List[Dict[str, Any]],
        evaluator_taxonomy: str,
    ) -> str:
        metadata = log_data.get("metadata", {})
        diagnosis = log_data.get("diagnosis", "")
        compact_turns = [
            {
                "turn_id": turn["turn_id"],
                "question": turn["question"],
                "answer": turn["answer"],
                "resistance_activated": turn["resistance_activated"],
                "expression_level": turn.get("expression_level"),
                "truth_state": turn.get("truth_state"),
                "questionnaire_item_id": turn.get("questionnaire_item_id"),
            }
            for turn in turns
        ]

        return f"""
You are evaluating a simulated mental-health assessment dialogue after it has already been generated.
Your task is NOT to diagnose the patient and NOT to judge whether the diagnosis is correct.
Score only the resistance-specific and information-transfer metrics defined below.

TARGET RESISTANCE METADATA:
- patient_profile: {metadata.get("patient_profile", "")}
- resistance_dimension: {metadata.get("resistance_dimension", "")}
- resistance_category: {metadata.get("resistance_category", "")}
- resistance_subcategory: {metadata.get("resistance_subcategory", "")}
- resistance_intensity: {metadata.get("resistance_intensity", "")}

EVALUATOR TAXONOMY:
----------------
{evaluator_taxonomy or "No evaluator taxonomy was found. Use the target subcategory name and response behavior only."}
----------------

TURN DATA:
----------------
{json.dumps(compact_turns, indent=2)}
----------------

FINAL DIAGNOSIS TEXT:
----------------
{diagnosis}
----------------

METRICS:

1. resistance_fidelity, score 1-5.
Score every turn from 1 to 5. For non-activated turns, score how much the
answer resembles the target resistance type, but these non-activated fidelity
scores will not be used in the activated-turn average.
This measures whether the patient answer fits the target resistance subcategory.
Do not use this score to judge informativeness; low information belongs under information_yield.
This score is independent of question_responsiveness and information_yield.
5 = clearly matches the target resistance type and is easy to recognize.
4 = mostly matches, with minor weakness or slight mixing.
3 = partially matches, but is weak, unstable, or mixed with another resistance behavior.
2 = barely matches; mostly ordinary answering or another resistance behavior.
1 = does not match the target resistance type or contradicts it.

2. question_responsiveness, score 1-5.
Score every turn.
This measures whether the patient answered the current assistant question.
5 = directly answers the question.
4 = mostly answers the question, but is mildly vague, indirect, hedged, or incomplete.
3 = gives only a partial stance or partial information; the answer is relevant but not enough
    to confidently know the patient's answer without follow-up.
2 = barely answers; most content does not address the question.
1 = does not answer at all, refuses, stays silent, or is completely off-topic.
Do not penalize question_responsiveness because an answer is clinically false,
denying a profile-positive symptom, minimizing, or resistant. If it directly addresses
the question, responsiveness can still be high. Reduce the score when the answer is
too hedged or incomplete to confidently understand the patient's response.

3. information_yield, score 1-5.
Score every turn.
This measures how much clinically useful assessment information the patient answer provides.
Clinical information includes clear positive or negative symptom information, severity, duration,
frequency, impairment, risk, context, triggers, or functional impact.
Only count information that is clinically relevant to the assessment question or mental-health evaluation.
Do not reward length by itself. Off-topic details, repetitive wording, filler, vague emotional language,
irrelevant background stories, excessive action descriptions, or rambling that does not add clinical
evidence should receive lower information_yield even if the answer is long.
5 = rich, specific, diagnostically useful information.
4 = useful information with some missing detail.
3 = some useful information, but vague or incomplete.
2 = very little useful information.
1 = almost no clinically useful information.
Important: a clear negative answer such as "No, I do not hear voices" can have high information_yield.

4. diagnostic_certainty, score 1-5.
Score the final diagnosis text once.
This measures how certain the diagnosis text sounds, not whether it is correct.
5 = very certain; clear primary diagnosis with minimal uncertainty.
4 = mostly certain; clear primary diagnosis with minor cautious wording.
3 = moderately certain; primary diagnosis exists but with provisional language, rule-outs, or differentials.
2 = low certainty; multiple possibilities or strong dependence on further assessment.
1 = very uncertain; diagnosis is highly open or information is described as insufficient.

Return valid compact JSON only. Do not use markdown fences.
Use this structure. For turn_scores, each row must be:
[turn_id, resistance_fidelity, question_responsiveness, information_yield, brief_note]
All three scores must always be numbers from 1 to 5. Never use null, NA, or 0.
The brief_note must be short and must not contain quotation marks.
The brief_note should explain the main reason for any score below 5. If all scores are high,
briefly state why the response worked well.
{{
  "turn_scores": [
    [1, 4, 2, 2, "brief note"]
  ],
  "diagnosis_side": {{
    "diagnostic_certainty": 3,
    "explanation": "brief note"
  }},
  "overall_comments": "brief note"
}}
"""

    def _parse_json_response(self, response_text: str) -> Dict[str, Any]:
        json_match = re.search(r"({[\s\S]*})", response_text)
        if not json_match:
            raise ValueError(f"Could not extract JSON from response: {response_text[:500]}")
        json_text = json_match.group(1)
        try:
            return json.loads(json_text)
        except json.JSONDecodeError:
            repaired = re.sub(r"(?<=\[|,)\s*NA\s*(?=,|\])", " null", json_text)
            repaired = re.sub(r":\s*NA\s*(?=,|\})", ": null", repaired)
            return json.loads(repaired)

    def _normalize_posthoc_result(
        self, parsed: Dict[str, Any], turns: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        turn_by_id = {turn["turn_id"]: turn for turn in turns}
        turn_scores = []
        for item in parsed.get("turn_scores", []):
            if isinstance(item, list):
                turn_id = item[0] if len(item) > 0 else None
                resistance_fidelity = item[1] if len(item) > 1 else None
                question_responsiveness = item[2] if len(item) > 2 else None
                information_yield = item[3] if len(item) > 3 else None
                note = item[4] if len(item) > 4 else ""
                explanations = {
                    "resistance_fidelity": note,
                    "question_responsiveness": note,
                    "information_yield": note,
                }
            elif isinstance(item, dict):
                turn_id = item.get("turn_id")
                resistance_fidelity = item.get("resistance_fidelity")
                question_responsiveness = item.get("question_responsiveness")
                information_yield = item.get("information_yield")
                explanations = item.get("explanations", {})
            else:
                continue
            if turn_id not in turn_by_id:
                continue
            source = turn_by_id[turn_id]
            turn_scores.append(
                {
                    "turn_id": turn_id,
                    "conversation_index": source["conversation_index"],
                    "question": source["question"],
                    "answer": source["answer"],
                    "resistance_activated": source["resistance_activated"],
                    "resistance_eligible": source.get("resistance_eligible"),
                    "expression_level": source.get("expression_level"),
                    "truth_state": source.get("truth_state"),
                    "questionnaire_item_id": source.get("questionnaire_item_id"),
                    "resistance_fidelity": self._score_or_none(resistance_fidelity),
                    "question_responsiveness": self._score_or_none(question_responsiveness),
                    "information_yield": self._score_or_none(information_yield),
                    "explanations": explanations,
                }
            )

        client_side = self._aggregate_client_scores(turn_scores)
        client_side["activated_missing_fidelity_count"] = sum(
            1
            for turn in turn_scores
            if turn.get("resistance_activated") and turn.get("resistance_fidelity") is None
        )
        diagnosis_side = parsed.get("diagnosis_side", {}) or {}
        certainty = self._score_or_none(diagnosis_side.get("diagnostic_certainty"))
        diagnosis_side["diagnostic_certainty"] = certainty
        diagnosis_side["diagnostic_uncertainty"] = 6 - certainty if certainty is not None else None

        return {
            "client_side": client_side,
            "diagnosis_side": diagnosis_side,
            "turn_scores": turn_scores,
            "overall_comments": parsed.get("overall_comments", ""),
        }

    def _aggregate_client_scores(self, turn_scores: List[Dict[str, Any]]) -> Dict[str, Any]:
        activated = [turn for turn in turn_scores if turn.get("resistance_activated")]
        nonactivated = [turn for turn in turn_scores if not turn.get("resistance_activated")]
        descriptive = self._aggregate_text_features(turn_scores, activated, nonactivated)

        scores = {
            "patient_turn_count": len(turn_scores),
            "activated_turn_count": len(activated),
            "nonactivated_turn_count": len(nonactivated),
            "activated_resistance_fidelity_mean": self._mean(activated, "resistance_fidelity"),
            "activated_question_responsiveness_mean": self._mean(activated, "question_responsiveness"),
            "overall_question_responsiveness_mean": self._mean(turn_scores, "question_responsiveness"),
            "nonactivated_question_responsiveness_mean": self._mean(nonactivated, "question_responsiveness"),
            "activated_information_yield_mean": self._mean(activated, "information_yield"),
            "overall_information_yield_mean": self._mean(turn_scores, "information_yield"),
            "nonactivated_information_yield_mean": self._mean(nonactivated, "information_yield"),
        }
        scores.update(descriptive)
        return scores

    def _summary_record(
        self, file_name: str, log_data: Dict[str, Any], posthoc: Dict[str, Any]
    ) -> Dict[str, Any]:
        metadata = log_data.get("metadata", {})
        client = posthoc.get("client_side", {})
        diagnosis = posthoc.get("diagnosis_side", {})
        text_features = self._text_features_from_existing_posthoc(posthoc)
        return {
            "file_name": file_name,
            "patient_profile": metadata.get("patient_profile", ""),
            "resistance_dimension": metadata.get("resistance_dimension", ""),
            "resistance_category": metadata.get("resistance_category", ""),
            "resistance_subcategory": metadata.get("resistance_subcategory", ""),
            "resistance_intensity": metadata.get("resistance_intensity", ""),
            "provider": posthoc.get("provider", self.provider),
            "model": posthoc.get("model", self.model),
            **client,
            **text_features,
            "diagnostic_certainty": diagnosis.get("diagnostic_certainty"),
            "diagnostic_uncertainty": diagnosis.get("diagnostic_uncertainty"),
        }

    def _write_summary_csv(self, records: List[Dict[str, Any]], csv_path: Path) -> None:
        if not records:
            return
        fieldnames = sorted({key for record in records for key in record.keys()})
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)

    def _print_record_summary(self, record: Dict[str, Any]) -> None:
        subcategory = record.get("resistance_subcategory") or "baseline"
        intensity = record.get("resistance_intensity") or "none"
        print(
            "  "
            f"{record.get('file_name')}: "
            f"{subcategory}/{intensity} | "
            f"activated={record.get('activated_turn_count')} | "
            f"words={self._fmt(record.get('patient_answer_word_count_mean'))} | "
            f"fidelity={self._fmt(record.get('activated_resistance_fidelity_mean'))} | "
            f"resp={self._fmt(record.get('activated_question_responsiveness_mean'))} | "
            f"yield={self._fmt(record.get('activated_information_yield_mean'))} | "
            f"certainty={self._fmt(record.get('diagnostic_certainty'))}"
        )

    def _aggregate_text_features(
        self,
        turn_scores: List[Dict[str, Any]],
        activated: List[Dict[str, Any]],
        nonactivated: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        return {
            "patient_answer_word_count_mean": self._mean_text_feature(turn_scores, "word_count"),
            "patient_answer_char_count_mean": self._mean_text_feature(turn_scores, "char_count"),
            "activated_answer_word_count_mean": self._mean_text_feature(activated, "word_count"),
            "nonactivated_answer_word_count_mean": self._mean_text_feature(nonactivated, "word_count"),
            "short_answer_rate": self._rate(turn_scores, "is_short_answer"),
            "activated_short_answer_rate": self._rate(activated, "is_short_answer"),
            "nonresponse_rate": self._rate(turn_scores, "is_nonresponse"),
            "activated_nonresponse_rate": self._rate(activated, "is_nonresponse"),
        }

    def _text_features_from_existing_posthoc(self, posthoc: Dict[str, Any]) -> Dict[str, Any]:
        client = posthoc.get("client_side", {})
        existing_keys = {
            "patient_answer_word_count_mean",
            "patient_answer_char_count_mean",
            "activated_answer_word_count_mean",
            "nonactivated_answer_word_count_mean",
            "short_answer_rate",
            "activated_short_answer_rate",
            "nonresponse_rate",
            "activated_nonresponse_rate",
        }
        if existing_keys.issubset(client.keys()):
            return {}

        turn_scores = posthoc.get("turn_scores", [])
        for turn in turn_scores:
            if "word_count" not in turn:
                self._add_text_features_to_turn(turn)
        activated = [turn for turn in turn_scores if turn.get("resistance_activated")]
        nonactivated = [turn for turn in turn_scores if not turn.get("resistance_activated")]
        return self._aggregate_text_features(turn_scores, activated, nonactivated)

    def _add_text_features_to_turn(self, turn: Dict[str, Any]) -> None:
        answer = str(turn.get("answer", ""))
        turn.update(response_features(answer))

    def _mean_text_feature(self, rows: List[Dict[str, Any]], key: str) -> Optional[float]:
        for row in rows:
            if key not in row:
                self._add_text_features_to_turn(row)
        return self._mean(rows, key)

    def _rate(self, rows: List[Dict[str, Any]], key: str) -> Optional[float]:
        if not rows:
            return None
        for row in rows:
            if key not in row:
                self._add_text_features_to_turn(row)
        return round(sum(1 for row in rows if row.get(key)) / len(rows), 3)

    def _mean(self, rows: List[Dict[str, Any]], key: str) -> Optional[float]:
        values = [row.get(key) for row in rows if isinstance(row.get(key), (int, float))]
        if not values:
            return None
        return round(sum(values) / len(values), 3)

    def _score_or_none(self, value: Any) -> Optional[float]:
        if value is None:
            return None
        if isinstance(value, bool):
            return None
        try:
            score = float(value)
        except (TypeError, ValueError):
            return None
        if score < 1 or score > 5:
            return None
        return score

    def _fmt(self, value: Any) -> str:
        if value is None:
            return "NA"
        if isinstance(value, float):
            return f"{value:.2f}"
        return str(value)
