# Resistant-Client Experiment Logs

This folder contains the cleaned conversation logs for the resistant-client simulation experiment.
It is separate from the upstream DSM5AgentFlow paper logs.

Structure:

- `baseline/`: cooperative-client baseline logs.
- `low/`: low-intensity resistant-client logs.
- `medium/`: medium-intensity resistant-client logs.
- `high/`: high-intensity resistant-client logs.
- `extreme/`: extreme stress-test logs.

Expected counts for this version:

- baseline: 25 conversations
- low: 300 conversations
- medium: 300 conversations
- high: 300 conversations
- extreme: 300 conversations

The logs contain the RAG-reprocessed diagnostic outputs and final evaluation
fields used in the thesis. Final metric tables and statistical outputs are
stored under `results/`. The local exploratory `chat_logs/` directory is not
part of this dataset.
