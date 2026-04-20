---
license: mit
library_name: transformers
pipeline_tag: token-classification
tags:
- pii
- ner
- token-classification
- privacy
---

# PII Token Classification Model

This repository contains a token-classification model published from the `pii-model-oss` training workflow.

## What It Is

- Fine-tuned for PII or address-entity detection
- Produced from the config-driven training pipeline in this repository
- Intended for research, benchmarking, prototyping, and privacy tooling experiments

## Expected Inputs

- raw text
- token-classification inference via `transformers.pipeline("ner", ...)`

## Notes

- Replace this card with run-specific details before publishing if you want a model-specific summary.
- Upstream datasets and base models retain their original licenses.
