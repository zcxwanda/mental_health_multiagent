# Chat Logs

The upstream DSM5AgentFlow paper logs are not included here, so they are not
mixed with the resistant-client experiment data.

The versioned dataset is stored in:

```text
datasets/chat_logs/main_experiment/
```

It contains all 1,225 conversations used in the final thesis analysis: 25
cooperative baselines and 300 conversations for each of the low, medium, high,
and extreme resistance conditions. The logs include the RAG-reprocessed
diagnostic outputs. The final derived metrics are stored separately under
`results/`.

Local exploratory runs remain under the ignored `chat_logs/` directory.
