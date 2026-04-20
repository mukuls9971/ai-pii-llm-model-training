# Standard PII Benchmark

This report summarizes the curated public standard-PII benchmark result included with the repository.

## Winning Run

- Run ID: `20260419_182820_xlm-roberta-standard-pii-target-max128`
- Published model: [`mukuls9971/xlm-roberta-base-standard-pii-en`](https://huggingface.co/mukuls9971/xlm-roberta-base-standard-pii-en)
- Backbone: `FacebookAI/xlm-roberta-base`
- Dataset: `ai4privacy/pii-masking-200k`
- Language filter: English only

## Top-Level Metrics

- Precision: `0.9445`
- Recall: `0.9524`
- F1: `0.9485`
- Accuracy: `0.9920`

## Practical Takeaways

- `max_length=128` outperformed the longer baseline used in the same sweep.
- Weighted loss was harmful for this configuration and was not selected.
- The remaining weak spot is `DOB`, while entities like `SSN`, `EMAIL`, and `USERNAME` are already strong.

## Included Artifacts

- Metrics: [docs/artifacts/standard-pii/metrics.json](../artifacts/standard-pii/metrics.json)
- Model card: [docs/artifacts/standard-pii/MODEL_CARD.md](../artifacts/standard-pii/MODEL_CARD.md)
- Dataset card: [docs/artifacts/standard-pii/DATASET_CARD.md](../artifacts/standard-pii/DATASET_CARD.md)
- Developer report: [docs/artifacts/standard-pii/developer_report.md](../artifacts/standard-pii/developer_report.md)
- Analysis report: [docs/artifacts/standard-pii/analysis_report.json](../artifacts/standard-pii/analysis_report.json)
- Training curve: [docs/artifacts/standard-pii/training_curves.png](../artifacts/standard-pii/training_curves.png)
