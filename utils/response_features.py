"""Deterministic text features used by resistance evaluation and analysis."""

import re


NONRESPONSE_MARKERS = {"...", "…", "[silence]", "silence", "no comment"}
MINIMAL_VOCALIZATIONS = {"huh", "uh", "um", "umm", "mmm", "mm", "nevermind"}


def response_features(answer: str) -> dict:
    words = re.findall(r"[A-Za-z0-9']+", answer)
    text = answer.strip().lower()
    verbal = re.sub(r"\[[^\]]*\]|\([^)]*\)|\*[^*]*\*", " ", text)
    verbal = re.sub(r"[^a-z0-9']+", " ", verbal).strip()
    is_nonresponse = (
        not text
        or text in NONRESPONSE_MARKERS
        or not verbal
        or verbal in MINIMAL_VOCALIZATIONS
    )
    return {
        "word_count": len(words),
        "char_count": len(answer.strip()),
        "is_short_answer": len(words) <= 3,
        "is_nonresponse": is_nonresponse,
    }
