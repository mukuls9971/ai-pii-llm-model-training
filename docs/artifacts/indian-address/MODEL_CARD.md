# Model Card

- Model: `google/muril-base-cased`
- Dataset: `data/generated/address_benchmark_v1`
- Run ID: `20260420_030651_muril-address-benchmark-v1`
- Train samples: `26728`
- Epochs: `4`
- Best metric: `0.8150418965869608`

## Intended Use
Fine-tuned token classification model for PII detection using the configured entity list.

## Limitations
- Metrics are only as representative as the configured dataset split.
- Rare entities can underperform on low-support examples.