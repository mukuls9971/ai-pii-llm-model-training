# Indian-Address Benchmark

This report summarizes the curated public benchmark for multilingual Indian-address tagging.

## Winning Run

- Run ID: `20260420_030651_muril-address-benchmark-v1`
- Published model: [`mukuls9971/muril-indian-address-ner-v1`](https://huggingface.co/mukuls9971/muril-indian-address-ner-v1)
- Backbone: `google/muril-base-cased`
- Dataset: `data/generated/address_benchmark_v1`

## Top-Level Metrics

- Precision: `0.7572`
- Recall: `0.8824`
- F1: `0.8150`
- Accuracy: `0.9478`

## Practical Takeaways

- MuRIL beat the HingBERT baseline on the mixed multilingual address task.
- Structural labels such as `ADDRESS_HOUSE`, `ADDRESS_STREET`, and `ADDRESS_PIN` are already strong.
- The main remaining failure mode is over-predicting `ADDRESS_LOCALITY` in non-address context.

## Included Artifacts

- Metrics: [docs/artifacts/indian-address/metrics.json](../artifacts/indian-address/metrics.json)
- Model card: [docs/artifacts/indian-address/MODEL_CARD.md](../artifacts/indian-address/MODEL_CARD.md)
- Dataset card: [docs/artifacts/indian-address/DATASET_CARD.md](../artifacts/indian-address/DATASET_CARD.md)
- Developer report: [docs/artifacts/indian-address/developer_report.md](../artifacts/indian-address/developer_report.md)
- Analysis report: [docs/artifacts/indian-address/analysis_report.json](../artifacts/indian-address/analysis_report.json)
- Training curve: [docs/artifacts/indian-address/training_curves.png](../artifacts/indian-address/training_curves.png)
