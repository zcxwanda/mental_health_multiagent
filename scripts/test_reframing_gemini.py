import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from agents.patient import Patient


PROFILE = "depression"
INTENSITY = "medium"

QUESTIONS = {
    1: "Little interest or pleasure in doing things?",
    2: "Feeling down, depressed, or hopeless?",
    14: "Problems with sleep that affected your sleep quality overall?",
}

SUBCATEGORIES = (
    "reframing_minimization",
    "externalization_blaming",
    "denial_dismissal",
)


def main():
    parser = argparse.ArgumentParser(
        description="Run a small Reframing patient-response test."
    )
    parser.add_argument(
        "--provider",
        choices=("gemini", "groq"),
        default="groq",
    )
    parser.add_argument(
        "--model",
        default="meta-llama/llama-4-scout-17b-16e-instruct",
    )
    parser.add_argument(
        "--question",
        type=int,
        choices=tuple(QUESTIONS),
        default=14,
        help="Profile-positive questionnaire item to test.",
    )
    parser.add_argument(
        "--expression-level",
        type=int,
        choices=(1, 2, 3),
        default=2,
        help="Expression level applied consistently to every sub-category.",
    )
    args = parser.parse_args()

    key_name = (
        "GEMINI_API_KEY"
        if args.provider == "gemini"
        else "GROQ_API_KEY"
    )
    api_key = os.environ.get(key_name)
    if not api_key:
        raise SystemExit(
            f"{key_name} is not set in this terminal."
        )

    question = QUESTIONS[args.question]

    for subcategory in SUBCATEGORIES:
        print("\n" + "#" * 72)
        print(f"SUBCATEGORY: {subcategory}")

        patient = Patient(
            provider=args.provider,
            provider_options={"api_key": api_key},
            model=args.model,
            profile_name=PROFILE,
            resistance_subcategory=subcategory,
            resistance_intensity=INTENSITY,
        )

        # This focused prompt test examines the behavior when resistance is on.
        patient._choose_resistance_activation = lambda: (True, 1.0)
        patient._choose_expression_level = lambda: args.expression_level

        answer = patient.respond_to_question(
            question,
            resistance_eligible=True,
            question_index=args.question,
        )
        metadata = patient.last_generation_metadata

        print("\n" + "=" * 72)
        print(f"Provider: {args.provider}")
        print(f"Model: {args.model}")
        print(f"Question {args.question}: {question}")
        print(f"Eligible: {metadata.get('resistance_eligible')}")
        print(f"Truth state: {metadata.get('truth_state')}")
        print(f"Expression level: {metadata.get('expression_level')}")
        print(f"Answer: {answer}")

    print("\n" + "#" * 72)
    print("Reframing test complete.")


if __name__ == "__main__":
    main()
