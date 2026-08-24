# Resistant Client Simulation for DSM5AgentFlow

This repository contains the code for a thesis extension of DSM5AgentFlow, the
multi-agent workflow introduced in *Trustworthy AI Psychotherapy: Multi-Agent
LLM Workflow for Counseling and Explainable Mental Disorder Diagnosis*.

The extension adds profile-based resistant-client simulation to the assessment
workflow. It is used to study how resistance changes the information collected
during a DSM-5 questionnaire and the diagnostic report produced afterwards.

The original project documentation is preserved in
[README_UPSTREAM.md](README_UPSTREAM.md).

## Main Additions

- a resistance taxonomy with 12 subcategories;
- low, medium, and high turn-level activation settings;
- an extreme stress-test condition;
- truth maps that restrict reframing to profile-positive questionnaire items;
- turn-level activation and expression metadata;
- Gemini support for conversation generation and evaluation;
- resumable experiment runners;
- RAG-based diagnosis regeneration from existing conversations;
- additional metrics for resistance fidelity, responsiveness, information
  yield, and diagnostic certainty;
- scripts for the thesis figures and statistical analyses.

## Repository Structure

```text
agents/
    patient.py                         resistant-client generation
    mental_health_assistant.py         assessment and diagnosis generation
datasets/
    documents/                         APA DSM-5 documents and questionnaire
    profiles/                          clinical profiles
    profile_truth_maps/                truth maps used by reframing
    resistance_profiles/               taxonomy, prompts, and intensity settings
    chat_logs/                         versioned conversation logs
results/
    metrics/                           conversation-level and grouped results
    statistics/                        statistical test outputs
    figures/                           figures generated from the final data
scripts/
    run_experiment_matrix.py           low/medium/high batch generation
    run_extreme_experiment.py           extreme stress-test generation
    rerun_diagnosis_with_rag.py        diagnosis regeneration with retrieval
    evaluate_diagnosis_only.py         diagnosis-only evaluator
    build_thesis_results.py            final tables and figures
    analyze_thesis_statistics.py       inferential analyses
    draw_thesis_workflow.py            workflow figure
evaluate_resistance_posthoc.py         client-side evaluation CLI
main.py                                main conversation CLI
```

## Setup

Create a Python environment and install the dependencies:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

For Gemini runs, set the API key in the shell:

```bash
export GEMINI_API_KEY="your-key"
```

Diagnosis retrieval uses an Ollama embedding model:

```bash
ollama serve
ollama pull nomic-embed-text
```

The questionnaire and APA documents are loaded from:

```text
datasets/documents/
```

## Resistance Configuration

Resistance is stored separately from the clinical profile. A resistant run
selects one subcategory and one intensity setting. The available categories are:

- `withholding`
- `diverting`
- `reframing`
- `contesting`
- `controlling`

Subcategory prompts are in:

```text
datasets/resistance_profiles/subcategories/
```

The low, medium, and high intensity settings are in:

```text
datasets/resistance_profiles/intensity/
```

Reframing eligibility is read from:

```text
datasets/profile_truth_maps/
```

## Data Used in the Thesis

The final experiment contains 1,225 conversations:

```text
baseline/    25 conversations
low/        300 conversations
medium/     300 conversations
high/       300 conversations
extreme/    300 conversations
```

The complete evaluated dataset is available in
`datasets/chat_logs/main_experiment/`. It contains all 1,225 conversations,
including the 300 extreme stress-test conversations, RAG-reprocessed diagnostic
outputs, and the evaluation fields used for the reported results. The final
metric tables and statistical outputs are available under `results/`.

The compact tables and figures used in the thesis are available in
[`results/`](results/).

The analysis scripts expect the final data to use the five-condition directory
structure shown above. Input paths are provided explicitly on the command line.

## Generate One Conversation

```bash
python main.py \
  --assistant_provider gemini \
  --assistant_model gemini-2.5-flash \
  --patient_provider gemini \
  --patient_model gemini-2.5-flash \
  --patient_profile depression \
  --resistance_subcategory vague_minimal_information \
  --resistance_intensity medium
```

## Generate Low, Medium, or High Batches

Run one probabilistic intensity at a time:

```bash
python scripts/run_experiment_matrix.py \
  --profiles depression anxiety ptsd bipolar schizophrenia \
  --intensity medium \
  --runs 5 \
  --assistant-provider gemini \
  --assistant-model gemini-2.5-flash \
  --patient-provider gemini \
  --patient-model gemini-2.5-flash \
  --logs-dir chat_logs/medium
```

The runner counts matching logs already present in the output directory, so the
same command can resume an interrupted batch.

## Generate the Extreme Stress Test

The thesis extreme condition activates resistance on every eligible turn and
uses Level 3 expression guidance. Reframing remains restricted by the truth map.

```bash
python scripts/run_extreme_experiment.py \
  --profiles depression anxiety ptsd bipolar schizophrenia \
  --reframing-mode truthmap_only \
  --target-runs 5 \
  --logs-dir chat_logs/extreme
```

Use `--dry-run` to inspect the planned jobs without calling a model.

## Regenerate Diagnoses with RAG

Existing conversations can be kept fixed while their diagnostic reports are
regenerated with retrieved APA documents:

```bash
python scripts/rerun_diagnosis_with_rag.py \
  chat_logs/high \
  --output-dir chat_logs/rag/high \
  --provider gemini \
  --evaluate
```

Run the command once for each condition directory. Existing output logs are
skipped unless `--force` is supplied.

## Evaluation

### Conversation and Diagnostic Evaluation

```bash
python utils/batch_evaluator.py \
  chat_logs/rag/high \
  --provider gemini \
  --model gemini-2.5-flash
```

### Resistance and Additional Evaluation

```bash
python evaluate_resistance_posthoc.py \
  chat_logs/rag/high \
  --provider gemini \
  --model gemini-2.5-flash
```

The added metrics are:

- `resistance_fidelity`
- `question_responsiveness`
- `information_yield`
- `diagnostic_certainty`

Useful options are:

```text
--limit N     evaluate the first N eligible logs
--force       recompute existing post-hoc results
--dry-run     write prompt previews without calling an LLM
```

## Reproduce Thesis Tables and Figures

First build the conversation-level dataset and descriptive outputs:

```bash
python scripts/build_thesis_results.py \
  --logs-dir /path/to/final_logs \
  --output-dir artifacts/thesis_results
```

Then run the inferential analyses:

```bash
python scripts/analyze_thesis_statistics.py \
  --input artifacts/thesis_results/conversation_level_metrics.csv \
  --output-dir artifacts/thesis_statistics
```

The statistical script produces the omnibus tests, pairwise comparisons,
confidence intervals, RQ3 association models, and the RQ4 reframing comparison
reported in the thesis.

Generate the workflow figure with:

```bash
python scripts/draw_thesis_workflow.py \
  --output-dir artifacts/thesis_workflow
```

## Tests

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
```

Exploratory logs, intermediate evaluator outputs, and slide-rendering files are
kept out of version control. The final conversation logs are included under
`datasets/chat_logs/main_experiment/`, and the selected tables and figures are
included under `results/`.
