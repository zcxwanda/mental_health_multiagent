"""Shared resistance taxonomy constants."""

DEFAULT_SUBCATEGORIES = (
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
)

REFRAMING_SUBCATEGORIES = frozenset(
    {
        "reframing_minimization",
        "externalization_blaming",
        "denial_dismissal",
    }
)
