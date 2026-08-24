# Experimental Results

This directory contains the compact results reported in the thesis. They were
generated from 1,225 evaluated conversations across the baseline, low, medium,
high, and extreme conditions.

- `metrics/` contains the conversation-level dataset and grouped summaries.
- `statistics/` contains the statistical test outputs.
- `figures/` contains the final result figures in PNG format.

The complete conversation logs are available under
`datasets/chat_logs/main_experiment/`. The CSV files here are the final outputs
reported in the thesis. To rebuild the same files from logs containing the
post-hoc evaluation fields, run:

```bash
python scripts/build_thesis_results.py \
  --logs-dir /path/to/final_logs \
  --output-dir artifacts/thesis_results

python scripts/analyze_thesis_statistics.py \
  --input artifacts/thesis_results/conversation_level_metrics.csv \
  --output-dir artifacts/thesis_statistics
```
