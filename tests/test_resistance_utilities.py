import json

from utils.resistance_config import DEFAULT_SUBCATEGORIES, REFRAMING_SUBCATEGORIES
from utils.resistance_posthoc_evaluator import ResistancePosthocEvaluator
from utils.response_features import response_features


def test_shared_resistance_categories():
    assert len(DEFAULT_SUBCATEGORIES) == 12
    assert len(set(DEFAULT_SUBCATEGORIES)) == 12
    assert REFRAMING_SUBCATEGORIES.issubset(DEFAULT_SUBCATEGORIES)


def test_response_features():
    assert response_features("[silence]")["is_nonresponse"] is True
    assert response_features("(looks down)")["is_nonresponse"] is True
    assert response_features("Not very good.") == {
        "word_count": 3,
        "char_count": 14,
        "is_short_answer": True,
        "is_nonresponse": False,
    }


def test_diagnostic_certainty_public_api(tmp_path):
    class FakeClient:
        def generate(self, model, prompt):
            assert "FINAL DIAGNOSIS TEXT" in prompt
            return {
                "response": json.dumps(
                    {
                        "turn_scores": [[1, 4, 3, 3, "partial answer"]],
                        "diagnosis_side": {
                            "diagnostic_certainty": 4,
                            "explanation": "clear conclusion",
                        },
                        "overall_comments": "ok",
                    }
                )
            }

    class FakeEvaluator:
        model = "fake-model"
        client = FakeClient()

    log_data = {
        "metadata": {"patient_profile": "depression"},
        "conversation": [
            {"role": "assistant", "content": "Hello"},
            {"role": "patient", "content": "Hello"},
            {"role": "assistant", "content": "How have you been feeling?"},
            {
                "role": "patient",
                "content": "Not very good.",
                "_generation": {"resistance_activated": True},
            },
        ],
        "diagnosis": "Major depressive disorder.",
    }
    evaluator = ResistancePosthocEvaluator(
        str(tmp_path),
        llm_evaluator=FakeEvaluator(),
    )

    result = evaluator.evaluate_diagnostic_certainty(log_data)

    assert result["diagnostic_certainty"] == 4
    assert result["diagnostic_uncertainty"] == 2
