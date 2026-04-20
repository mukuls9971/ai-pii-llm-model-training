# Model Card

- Model: `FacebookAI/xlm-roberta-base`
- Dataset: `ai4privacy/pii-masking-200k`
- Run ID: `20260419_182820_xlm-roberta-standard-pii-target-max128`
- Train samples: `34800`
- Epochs: `4`
- Best metric: `0.9484582154029495`

## Intended Use
Fine-tuned token classification model for PII detection using the configured entity list.

## Limitations
- Metrics are only as representative as the configured dataset split.
- Rare entities can underperform on low-support examples.