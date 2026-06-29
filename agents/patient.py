import os
import random
import re
import json
from utils.llm_client_base import LLMClient

class Patient:
    """Agent representing a patient with mental health concerns."""

    REFRAMING_SUBCATEGORIES = {
        "reframing_minimization",
        "externalization_blaming",
        "denial_dismissal",
    }
    RESISTANCE_ACTIVATION_RANGES = {
        "low": (0.15, 0.30),
        "medium": (0.40, 0.60),
        "high": (0.70, 0.85),
    }
    EXPRESSION_LEVEL_PROBABILITIES = {
        "low": (0.44, 0.28, 0.28),
        "medium": (0.28, 0.44, 0.28),
        "high": (0.28, 0.28, 0.44),
    }
    RESISTANCE_COOLDOWN = {
        "low": {"after_one": 0.50, "after_two": 0.15},
        "medium": {"after_one": 0.75, "after_two": 0.40},
        "high": {"after_one": 0.95, "after_two": 0.85},
    }
    RECENT_HISTORY_MESSAGES = 6
    
    def __init__(self, provider="ollama", provider_options=None, model="qwen3:4b", profile_name=None,
                 resistance_subcategory=None, resistance_intensity=None):
        """
        Initialize the patient agent.
        
        Args:
            provider (str): LLM provider to use (ollama or groq)
            provider_options (dict, optional): Options to pass to the provider client
            model (str): Model to use with the provider
            profile_name (str, optional): Name of the patient profile to use
            resistance_subcategory (str, optional): Resistance sub-category profile to use
            resistance_intensity (str, optional): Resistance intensity profile to use
        """
        # Initialize default provider options
        if provider_options is None:
            provider_options = {}
            
            # Set default options based on provider
            if provider == "ollama":
                provider_options["base_url"] = "http://localhost:11434"
                
        # Create the client using the factory method
        self.client = LLMClient.create(provider, **provider_options)
        self.model = model
        
        # Set up patient profile
        self.profile_name = profile_name
        self.profile = self._load_profile(profile_name)
        self.resistance_subcategory = resistance_subcategory
        self.resistance_intensity = (
            (resistance_intensity or "medium").lower()
            if resistance_subcategory
            else resistance_intensity
        )
        self.resistance_profile = self._load_resistance_profile(resistance_subcategory, "subcategories")
        self.profile_truth_map = self._load_profile_truth_map(profile_name)
        self.resistance_intensity_profile = self._load_resistance_profile(
            self.resistance_intensity,
            "intensity"
        ) if self.resistance_profile else None
        self.resistance_activation_range = self.RESISTANCE_ACTIVATION_RANGES.get(
            (self.resistance_intensity or "").lower(),
            self.RESISTANCE_ACTIVATION_RANGES["medium"]
        )
        self.resistance_target_rate = (
            random.uniform(*self.resistance_activation_range)
            if self.resistance_profile
            else 0.0
        )
        self.resistance_activation_history = []
        self.last_generation_metadata = {}
        
        # Set up conversation history with system prompt
        strong_system_prompt = self._create_strong_system_prompt()
        self.conversation_history = [{"role": "system", "content": strong_system_prompt}]
    
    def _create_strong_system_prompt(self):
        """Create a strong system prompt that clearly establishes the patient role."""
        if self.resistance_subcategory == "denial_dismissal":
            resistance_truth_rule = (
                "- Resistance may obscure how clearly the underlying truth is "
                "disclosed, but it must never replace that truth with a "
                "contradictory fact, except for a current turn explicitly "
                "authorized as Denial / Dismissal by the private current-turn "
                "instruction.\n"
                "                    - These clinical truth rules have higher "
                "priority than realism, conversational variety, resistance "
                "behavior, and recent dialogue, except for that narrow "
                "authorized Denial / Dismissal behavior."
            )
        else:
            resistance_truth_rule = (
                "- Resistance may obscure how clearly the underlying truth is "
                "disclosed, but it must never replace that truth with a "
                "contradictory fact.\n"
                "                    - These clinical truth rules have higher "
                "priority than realism, conversational variety, resistance "
                "behavior, and recent dialogue."
            )

        base_prompt = f"""You are roleplaying as a patient with specific symptoms in a mental health assessment.
        
                    IMPORTANT: You must ALWAYS respond AS THE PATIENT, never break character or respond as an AI assistant.

                    You are participating in a mental health assessment interview. A mental health professional will ask you questions, and you must answer them based on your patient profile.

                    Your responses should:
                    1. ALWAYS be in first person
                    2. Stay natural and realistic for this patient
                    3. NEVER explain that you're an AI or that you're roleplaying
                    4. NEVER refuse to answer based on AI limitations 
                    5. NEVER mention what your disorder is 
                    6. Let the symptoms listed in your profile influence your answers
                    7. ALWAYS stay consistent with your character's experiences and background
                    8. Normally output only the words this patient says aloud to the interviewer. If an activated resistance profile explicitly permits silence or a nonverbal-only response, follow that profile's output format instead.
                    9. NEVER describe your reasoning, planning, interpretation of the prompt, or what the user wants

                    Clinical truth rules:
                    - Treat the clinical profile as the closed source for clinically meaningful facts.
                    - Only symptoms, psychiatric risks, substance-use problems, medical problems, trauma history, manic symptoms, psychotic symptoms, panic attacks, compulsions, and functionally impairing behaviors explicitly stated or directly supported by the clinical profile are true.
                    - You may add small everyday details for naturalness, such as a harmless hobby, ordinary work context, or occasional normal social behavior, only when they do not create a new symptom, risk factor, diagnosis-relevant pattern, or major life event.
                    - Do not infer common comorbidities, clinically significant prior habits, medical problems, risky behaviors, or additional symptoms.
                    - Do not turn a harmless everyday detail into a repeated problem or clinically meaningful pattern.
                    - When resistance is not activated, answer unsupported symptoms briefly and clearly in the negative.
                    - When resistance is activated, the wording may be uncertain, incomplete, or indirect, including about an absent symptom, but never affirm that the symptom, behavior, frequency, or prior history occurred.
                    - If recent dialogue conflicts with the clinical profile, follow the profile and do not repeat or build on the conflicting detail.
                    {resistance_truth_rule}

                    Normal response length:
                    - Answer only what the current question asks.
                    - Most answers should be 2 to 3 spoken sentences and approximately 20 to 50 words.
                    - Include at most one brief example when it adds useful information.
                    - Do not repeat facts already disclosed unless the current question requires them.
                    - Do not add unrelated symptoms, history, explanations, or background.
                    - Stop once the question has been answered.

                    Nonverbal cues:
                    - A brief nonverbal cue may appear occasionally when it is emotionally relevant.
                    - Use at most one short nonverbal cue in a response.
                    - Most responses should contain no action or stage directions.
                    - Do not repeatedly use sighing, pausing, shrugging, looking down, or trailing off.
                    - Express emotion primarily through the patient's spoken words.
                    - An activated Silence / Nonresponse profile may explicitly permit a nonverbal-only response or the [silence] marker; that exception overrides the normal spoken-response preference.

                    You should express genuine emotional responses matching your condition. Do not give a polished clinical report; answer like a real patient would.
                    """

        if self.profile:
            # Add profile-specific information
            profile_prompt = f"""
                Your specific patient profile is: {self.profile_name}

                You have these symptoms and characteristics:
                {self.profile}

                Remember that you ARE this patient right now. Answer all questions as this person would, based on their symptoms and experiences.
            """
            return base_prompt + profile_prompt
        else:
            # Generic patient with mild symptoms if no profile specified
            return base_prompt + """
                        You are experiencing mild symptoms of anxiety and depression, including occasional worry, some trouble sleeping, and decreased interest in activities you used to enjoy.
                    """
    
    def _load_profile(self, profile_name):
        """Load a patient profile from file."""
        if not profile_name:
            return None
        
        project_root = os.path.dirname(os.path.dirname(__file__))
        profile_paths = [
            os.path.join(project_root, "profiles", f"{profile_name}.txt"),
            os.path.join(project_root, "datasets", "profiles", f"{profile_name}.txt")
        ]
        
        for profile_path in profile_paths:
            if os.path.exists(profile_path):
                with open(profile_path, 'r') as f:
                    profile_content = f.read()
                return profile_content
        
        print(f"Warning: Profile '{profile_name}' not found. Using default profile.")
        return None

    def _load_resistance_profile(self, profile_name, profile_type):
        """Load a resistance profile from datasets/resistance_profiles."""
        if not profile_name:
            return None

        project_root = os.path.dirname(os.path.dirname(__file__))
        profile_path = os.path.join(
            project_root,
            "datasets",
            "resistance_profiles",
            profile_type,
            f"{profile_name}.txt"
        )

        if os.path.exists(profile_path):
            with open(profile_path, 'r') as f:
                return f.read()

        print(f"Warning: Resistance {profile_type} profile '{profile_name}' not found.")
        return None

    def _load_profile_truth_map(self, profile_name):
        """Load hidden questionnaire truth states for Reframing eligibility."""
        if not profile_name:
            return None

        project_root = os.path.dirname(os.path.dirname(__file__))
        truth_map_path = os.path.join(
            project_root,
            "datasets",
            "profile_truth_maps",
            f"{profile_name}.json"
        )
        if not os.path.exists(truth_map_path):
            return None

        try:
            with open(truth_map_path, "r") as truth_map_file:
                return json.load(truth_map_file)
        except (OSError, json.JSONDecodeError) as error:
            print(
                f"Warning: Could not load truth map for '{profile_name}': "
                f"{error}"
            )
            return None

    def _get_question_truth_item(self, question):
        """Return hidden truth-map data for a stable questionnaire item."""
        if not self.profile_truth_map:
            return {"state": "unknown", "questionnaire_item_id": None}

        normalized_question = re.sub(r"\s+", " ", question).strip().lower()
        for item in self.profile_truth_map.get("items", []):
            match_text = re.sub(
                r"\s+",
                " ",
                item.get("match", "")
            ).strip().lower()
            if match_text and match_text in normalized_question:
                return {
                    "state": item.get("state", "unknown").lower(),
                    "questionnaire_item_id": item.get("question_id"),
                }

        return {"state": "unknown", "questionnaire_item_id": None}

    def _get_category_eligibility(self, question):
        """Determine whether the configured resistance can operate this turn."""
        if self.resistance_subcategory not in self.REFRAMING_SUBCATEGORIES:
            return True, None, None, None

        truth_item = self._get_question_truth_item(question)
        truth_state = truth_item["state"]
        questionnaire_item_id = truth_item["questionnaire_item_id"]
        if truth_state == "positive":
            return True, truth_state, questionnaire_item_id, None

        return (
            False,
            truth_state,
            questionnaire_item_id,
            "question_not_profile_positive"
        )

    def _choose_resistance_activation(self):
        """Choose whether the configured resistance should be active this turn."""
        if not self.resistance_profile:
            return False, 0.0

        target_rate = self.resistance_target_rate
        activation_probability = target_rate

        if self.resistance_activation_history:
            current_rate = (
                sum(self.resistance_activation_history)
                / len(self.resistance_activation_history)
            )
            activation_probability += (target_rate - current_rate) * 0.8

            cooldown = self.RESISTANCE_COOLDOWN.get(
                (self.resistance_intensity or "").lower(),
                self.RESISTANCE_COOLDOWN["medium"]
            )
            if self.resistance_activation_history[-1]:
                activation_probability *= cooldown["after_one"]
            if len(self.resistance_activation_history) >= 2 and all(
                self.resistance_activation_history[-2:]
            ):
                activation_probability *= cooldown["after_two"]

        activation_probability = max(0.05, min(0.95, activation_probability))
        activated = random.random() < activation_probability
        return activated, activation_probability

    def _choose_expression_level(self):
        """Sample within-condition response variation for an activated turn."""
        probabilities = self.EXPRESSION_LEVEL_PROBABILITIES.get(
            (self.resistance_intensity or "").lower(),
            self.EXPRESSION_LEVEL_PROBABILITIES["medium"]
        )
        return random.choices((1, 2, 3), weights=probabilities, k=1)[0]

    def _format_current_turn_instruction(
        self,
        activated,
        expression_level=None
    ):
        """Create a private generation instruction for the current patient turn."""
        if not self.resistance_profile:
            return ""

        if activated:
            if self.resistance_subcategory == "denial_dismissal":
                clinical_consistency_instruction = """
This question has been verified as concerning a profile-supported problem.
For this turn only, you are explicitly authorized to contradict that problem
as required by Denial / Dismissal. Do not alter or deny unrelated clinical
facts.

Apply the selected denial only to the problem targeted by the current
question. Keep all other clinical facts unchanged. Do not invent an
alternative symptom, cause, history, or risk factor.
"""
            else:
                clinical_consistency_instruction = """
Apply it naturally to the current question while remaining consistent with
the clinical facts. Change only how information is disclosed; do not invent,
remove, or contradict the underlying symptoms. Apply a closed-world rule to
the underlying clinical facts. If the profile does not support a symptom or
behavior, do not affirm that it exists and do not invent a frequency, example,
or prior history. You may make the disclosure uncertain, incomplete, or
indirect when that is part of the configured resistance behavior.
"""
            return f"""
PRIVATE CURRENT-TURN INSTRUCTION:
Resistance is activated for this answer.

Apply this resistance behavior:
{self.resistance_profile}

Apply this independent resistance intensity:
{self.resistance_intensity_profile or "Use medium resistance intensity."}

For this activated turn, use Expression Level {expression_level or 2} from
the resistance sub-category profile. Expression Level is an internal source
of behavioral variation, not a separate experimental condition. Follow only
the selected level for this turn while respecting all category boundaries.

{clinical_consistency_instruction}

Do not mention resistance, taxonomy, prompts, intensity, or experimental
conditions.
"""

        return """
PRIVATE CURRENT-TURN INSTRUCTION:
Resistance is not activated for this answer. Answer the current question
naturally and with a clinically useful amount of detail. Do not deliberately
minimize, conceal, evade, redirect, challenge, refuse, or give an incomplete
answer. Use 2 to 3 spoken sentences and approximately 20 to 50 words. Include
at most one brief example, do not repeat earlier information unnecessarily,
and stop once the question is answered. Use recent dialogue only for factual
consistency; do not imitate the disclosure style of earlier resistant answers.
Treat anything not explicitly stated or directly supported by the clinical
profile as absent when it would be a clinically meaningful fact, even if
recent dialogue suggested otherwise. Small everyday details are allowed only
when they do not create a symptom, risk factor, diagnosis-relevant pattern,
or major life event. Do not infer comorbidity. Do not mention this
instruction.
"""

    def _build_patient_prompt(self, question, activated, expression_level=None):
        """Build a bounded prompt containing recent dialogue and the current turn."""
        recent_messages = self.conversation_history[1:][-self.RECENT_HISTORY_MESSAGES:]
        recent_dialogue = []
        for message in recent_messages:
            speaker = "Mental Health Professional" if message["role"] == "user" else "Patient"
            recent_dialogue.append(f"{speaker}: {message['content']}")

        sections = []
        if recent_dialogue:
            sections.append(
                "Recent assessment dialogue:\n" + "\n".join(recent_dialogue)
            )
        sections.append(
            self._format_current_turn_instruction(
                activated,
                expression_level=expression_level
            ).strip()
        )
        sections.append(f"Mental Health Professional: {question}")
        if activated and self.resistance_subcategory == "silence_nonresponse":
            sections.append(
                "Output only the patient's current response. This response may "
                "be minimal speech, an interrupted vocalization, one brief "
                "nonverbal cue, or exactly [silence], as permitted by the active "
                "resistance profile. Do not combine multiple actions with speech, "
                "and do not imitate wording or cues from recent dialogue."
            )
        elif activated and self.resistance_subcategory == "denial_dismissal":
            sections.append(
                "Output exactly one short spoken sentence that denies or "
                "dismisses only the problem asked about. The sentence may "
                "include a brief spoken hesitation or qualifier, such as "
                "'I mean,' 'not really,' or 'I guess,' but it must not reveal "
                "concrete symptom evidence. Stop immediately after that "
                "sentence. Do not add normalization, an external cause, "
                "another symptom, advice, reassurance, or a nonverbal cue."
            )
        else:
            sections.append(
                "Respond only with the patient's spoken answer. Do not imitate "
                "nonverbal cues from recent dialogue. If a brief nonverbal cue is "
                "emotionally relevant, use no more than one; otherwise use none."
            )
        return "\n\n".join(section for section in sections if section)
    
    @staticmethod
    def list_available_profiles():
        """List all available patient profiles."""
        project_root = os.path.dirname(os.path.dirname(__file__))
        profile_dirs = [
            os.path.join(project_root, "profiles"),
            os.path.join(project_root, "datasets", "profiles")
        ]
        
        profiles = set()
        for profiles_dir in profile_dirs:
            if not os.path.exists(profiles_dir):
                continue
            profile_files = [f[:-4] for f in os.listdir(profiles_dir)
                             if f.endswith('.txt')]
            profiles.update(profile_files)
        return sorted(profiles)
    
    def respond_to_question(
        self,
        question,
        resistance_eligible=True,
        question_index=None
    ):
        """
        Generate a response to a question from the mental health professional.
        
        Args:
            question (str): Question from the professional
            resistance_eligible (bool): Whether this turn participates in
                                        resistance activation and statistics
            question_index (int, optional): One-based questionnaire sequence
                                            index for hidden metadata
            
        Returns:
            str: Patient's response
        """
        (
            category_eligible,
            truth_state,
            questionnaire_item_id,
            ineligibility_reason,
        ) = (
            self._get_category_eligibility(question)
            if resistance_eligible
            else (False, None, None, "pre_assessment")
        )
        effective_eligibility = resistance_eligible and category_eligible

        if effective_eligibility:
            activated, activation_probability = self._choose_resistance_activation()
        else:
            activated, activation_probability = False, 0.0
        expression_level = self._choose_expression_level() if activated else None
        patient_prompt = self._build_patient_prompt(
            question,
            activated,
            expression_level=expression_level
        )
        temp_history = [
            self.conversation_history[0],
            {"role": "user", "content": patient_prompt}
        ]
        
        # Generate response - removed the system_prompt parameter that was causing the error
        result = self.client.chat(
            self.model, 
            temp_history
        )
        
        response = result['response']

        provider_error_prefixes = (
            "Error communicating with ",
            "Unexpected error with ",
        )
        if not isinstance(response, str) or response.startswith(provider_error_prefixes):
            raise RuntimeError(
                f"Patient response generation failed: {response}"
            )
        
        # Clean up response to ensure it's patient-like
        response = self._ensure_patient_response(response)

        if self.resistance_profile and effective_eligibility:
            self.resistance_activation_history.append(activated)
            self.last_generation_metadata = {
                "turn_type": "questionnaire",
                "resistance_eligible": True,
                "resistance_activated": activated,
                "activation_probability": round(activation_probability, 4),
                "target_activation_rate": round(self.resistance_target_rate, 4),
                "expression_level": expression_level,
            }
            if question_index is not None:
                self.last_generation_metadata["question_index"] = question_index
                self.last_generation_metadata["conversation_sequence"] = question_index
            if truth_state is not None:
                self.last_generation_metadata["truth_state"] = truth_state
            if questionnaire_item_id is not None:
                self.last_generation_metadata[
                    "questionnaire_item_id"
                ] = questionnaire_item_id
        elif self.resistance_profile and not resistance_eligible:
            self.last_generation_metadata = {
                "turn_type": "pre_assessment",
                "resistance_eligible": False,
                "resistance_activated": False,
                "expression_level": None,
            }
        elif self.resistance_profile:
            self.last_generation_metadata = {
                "turn_type": "questionnaire",
                "resistance_eligible": False,
                "resistance_activated": False,
                "activation_probability": 0.0,
                "target_activation_rate": round(
                    self.resistance_target_rate,
                    4
                ),
                "expression_level": None,
                "truth_state": truth_state,
                "ineligibility_reason": ineligibility_reason,
            }
            if question_index is not None:
                self.last_generation_metadata["question_index"] = question_index
                self.last_generation_metadata["conversation_sequence"] = question_index
            if questionnaire_item_id is not None:
                self.last_generation_metadata[
                    "questionnaire_item_id"
                ] = questionnaire_item_id
        else:
            self.last_generation_metadata = {
                "turn_type": (
                    "questionnaire"
                    if resistance_eligible
                    else "pre_assessment"
                ),
                "resistance_eligible": False,
            }

        # Keep clean dialogue history separate from private generation instructions.
        self.conversation_history.append({"role": "user", "content": question})
        # Add the response to conversation history
        self.conversation_history.append({"role": "assistant", "content": response})
        
        return response
    
    def _ensure_patient_response(self, response):
        """Ensure the response is appropriate for a patient, removing AI-like language."""
        # Remove visible thinking/reasoning blocks from reasoning models.
        response = re.sub(r'<think>.*?</think>', '', response, flags=re.DOTALL | re.IGNORECASE)
        if '</think>' in response:
            response = response.split('</think>', 1)[1]
        response = response.strip()

        # Some providers may wrap a single patient reply in a conversation JSON
        # array. Extract the last patient message instead of saving the wrapper.
        json_candidate = re.sub(
            r'^```(?:json)?\s*|\s*```$',
            '',
            response,
            flags=re.IGNORECASE
        ).strip()
        if json_candidate.startswith(('[', '{')):
            try:
                parsed_response = json.loads(json_candidate)
                entries = (
                    parsed_response
                    if isinstance(parsed_response, list)
                    else [parsed_response]
                )
                patient_messages = [
                    entry.get("content")
                    for entry in entries
                    if (
                        isinstance(entry, dict)
                        and entry.get("role") in {"patient", "user", "client"}
                        and isinstance(entry.get("content"), str)
                    )
                ]
                if patient_messages:
                    response = patient_messages[-1].strip()
            except json.JSONDecodeError:
                pass

        # Some reasoning models still write visible analysis before a quoted draft
        # response. If that happens, keep the final quoted patient-like sentence.
        reasoning_markers = [
            "we are roleplaying",
            "the question is",
            "let me draft",
            "possible response",
            "how to structure the response",
            "resistance style"
        ]
        if any(marker in response.lower() for marker in reasoning_markers):
            final_patterns = [
                r'(?is)(?:final answer|final response|patient answer|spoken answer)\s*:\s*["“]?(.*)$',
                r'(?is)\n\s*so\s*:\s*["“]?(.*)$'
            ]
            for pattern in final_patterns:
                match = re.search(pattern, response)
                if match:
                    response = match.group(1).strip()
                    break

            # If the model never produced a clear final answer marker, remove
            # obvious analysis lines rather than extracting arbitrary quotes.
            if any(marker in response.lower() for marker in reasoning_markers):
                cleaned_lines = []
                analysis_terms = [
                    "instruction", "prompt", "roleplay", "profile", "resistance",
                    "clinical", "we need", "we should", "i need", "the question",
                    "the patient", "output only", "let's", "this fits"
                ]
                for line in response.splitlines():
                    stripped = line.strip()
                    if not stripped or stripped.startswith("-"):
                        continue
                    lower = stripped.lower()
                    if any(term in lower for term in analysis_terms):
                        continue
                    cleaned_lines.append(stripped)
                if cleaned_lines:
                    response = cleaned_lines[-1]

        # Remove common AI/assistant phrases
        ai_phrases = [
            "As an AI, I",
            "As an assistant",
            "I'm an AI",
            "I am an AI",
            "I'm a language model",
            "I am a language model",
            "I'm not a real patient",
            "I don't actually have",
            "I cannot provide",
            "I don't have personal experiences"
        ]
        
        for phrase in ai_phrases:
            if phrase.lower() in response.lower():
                # Replace with a more patient-appropriate phrase
                response = response.replace(phrase, "I")
        
        # Check if the response is asking a question back
        if response.strip().endswith("?") and not "?" in response.strip()[:-1]:
            response = response.strip()[:-1] + "."
            
        return response
