# Resistant Client Simulation for DSM5AgentFlow

This repository contains my thesis extension of DSM5AgentFlow, based on the multi-agent mental health assessment workflow introduced in *Trustworthy AI Psychotherapy: Multi-Agent LLM Workflow for Counseling and Explainable Mental Disorder Diagnosis*.

The main addition is profile-based resistant-client simulation. The goal is to study how different types and intensities of client resistance affect conversation quality, diagnostic quality, and basic dialogue features in simulated DSM-5 assessment conversations.

For the original upstream project documentation, see [README_UPSTREAM.md](README_UPSTREAM.md).

## Project Focus

The resistant-client experiment compares cooperative and resistant simulated clients under the same clinical profiles and DSM-5 Level 1 questionnaire workflow.

The main research questions are:

- How does profile-based client resistance affect overall conversation quality?
- How does client resistance affect diagnostic quality?
- What is the association between conversation quality and diagnostic quality?
- How does resistance change conversation characteristics such as responsiveness, information yield, silence, redirection, and verbosity?

## What This Fork Adds

This fork adds:

- profile-based resistant-client simulation in the patient agent;
- resistance dimensions, categories, subcategories, and intensities;
- low, medium, and high resistance activation control;
- truth-map support for reframing-style resistance;
- per-turn resistance metadata in generated logs;
- Gemini provider support for generation and evaluation;
- a batch runner that can resume interrupted experiments;
- a post-hoc client-side evaluator;
- plotting scripts for report figures;
- the cleaned resistant-client experiment logs used for the current analysis.

## Resistance Profile Structure

Resistance is represented separately from the clinical profile. Each resistant run can specify:

- `resistance_dimension`: `content` or `interaction`;
- `resistance_category`: for example `withholding`, `diverting`, `reframing`, `contesting`, or `controlling`;
- `resistance_subcategory`: the concrete resistance behavior;
- `resistance_intensity`: `low`, `medium`, or `high`.

Resistance profiles are stored in:

```text
datasets/resistance_profiles/
```

The taxonomy is organized around two broad dimensions:

- `content`: resistance that changes, withholds, reframes, or redirects clinical information;
- `interaction`: resistance that challenges, controls, or disrupts the assessment interaction.

Current resistance categories include:

- `withholding`
- `diverting`
- `reframing`
- `contesting`
- `controlling`

Subcategory prompts are stored in:

```text
datasets/resistance_profiles/subcategories/
```

Intensity profiles are stored in:

```text
datasets/resistance_profiles/intensity/
```

Truth maps for reframing-related resistance are stored in:

```text
datasets/profile_truth_maps/
```

The shorter taxonomy used by the post-hoc evaluator is stored in:

```text
datasets/resistance_profiles/evaluator_taxonomy.txt
```

## Data

This fork does not include the upstream DSM5AgentFlow paper logs, so they are not mixed with the resistant-client experiment data.

The cleaned logs for this experiment are stored in:

```text
datasets/chat_logs/resistance_experiment_5profiles_5runs/
```

Current structure:

```text
baseline/   25 conversations
low/        300 conversations
medium/     300 conversations
high/       300 conversations
```


## Running a Single Conversation

Example:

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

Available resistance intensities:

```text
low
medium
high
```

## Running Experiment Batches

Use the batch runner:

```bash
python scripts/run_experiment_matrix.py \
  --profiles depression anxiety ptsd bipolar schizophrenia \
  --intensity medium \
  --runs 5 \
  --assistant-provider gemini \
  --assistant-model gemini-2.5-flash \
  --patient-provider gemini \
  --patient-model gemini-2.5-flash \
  --logs-dir chat_logs/my_resistance_run
```

The runner skips matching logs that already exist, so interrupted runs can be started again.
To run all three intensities, run the same command separately with `--intensity low`, `--intensity medium`, and `--intensity high`.

## Evaluation

This project uses two evaluation layers.

### Original DSM5AgentFlow Evaluator

The original evaluator measures conversation and diagnostic quality, including:

- DSM coverage;
- clinical relevance;
- consistency;
- diagnostic justification;
- empathy;
- diagnosis classification accuracy;
- text-match diagnosis accuracy.

Run the original evaluator on a folder of chat logs:

```bash
python utils/batch_evaluator.py \
  chat_logs/my_resistance_run \
  --provider gemini \
  --model gemini-2.5-flash
```

### Post-Hoc Client-Side Evaluator

The added post-hoc evaluator measures resistant-client behavior in logs that have already been generated.

Added metrics:

- `resistance_fidelity`: whether the response matches the intended resistance type;
- `question_responsiveness`: how directly the client answers the clinician question;
- `information_yield`: how much useful clinical information the response provides;
- `diagnostic_certainty`: how confident or tentative the final diagnostic text appears.

Run post-hoc evaluation:

```bash
python evaluate_resistance_posthoc.py \
  chat_logs/my_resistance_run \
  --provider gemini \
  --model gemini-2.5-flash
```

Useful options:

```text
--limit N     evaluate only the first N eligible logs
--force       recompute logs that already contain posthoc_evaluation
--dry-run     write prompt previews without calling an LLM
```

Outputs are written to:

```text
chat_logs/my_resistance_run/posthoc_eval/
```

Each evaluated log also receives a `posthoc_evaluation` field.

## Plotting Figures

Generate report figures after the original evaluator and post-hoc evaluator outputs are available:

```bash
python scripts/plot_final_report_figures.py
```

The plotting script uses the default result folders created by the experiment scripts. If result folders are moved or renamed, update the input paths in the plotting command.

Default output:

```text
analysis/resistance_experiment_figures/
```

The plotting script produces intensity-level, category-level, subcategory-level, and combined evaluator figures.
These figures are analysis outputs and may still need selection, renaming, or formatting before being used as final thesis figures.

## Key Files

```text
agents/patient.py                         resistant-client simulation
agents/mental_health_assistant.py         assistant and diagnosis flow
main.py                                   CLI entry point
evaluate_resistance_posthoc.py            post-hoc evaluator CLI
utils/resistance_posthoc_evaluator.py     post-hoc evaluator implementation
scripts/run_experiment_matrix.py          batch runner for experiment matrices
scripts/plot_final_report_figures.py      report figure generation
datasets/resistance_profiles/             resistance prompts and taxonomy
datasets/profile_truth_maps/              symptom truth maps
datasets/chat_logs/resistance_experiment_5profiles_5runs/
```

## Local Outputs

Large generated outputs are not uploaded by default, including temporary chat logs, evaluator outputs, draft figures, and test folders:

```text
chat_logs/
analysis/
tmp_eval_test/
```

Final selected logs, summaries, and figures can be added when they are used in the thesis. The cleaned resistant-client log set currently included with this fork is stored under:

```text
datasets/chat_logs/resistance_experiment_5profiles_5runs/
```
