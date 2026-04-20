# Dataset Generation

This repository ships two dataset-generation workflows:

- `indian_address_v1`: fully synthetic multilingual Indian-address tagging data
- `address_benchmark_v1`: mixed benchmark data built from the synthetic set plus public upstream datasets

## 1. Synthetic Indian-Address Dataset

Implementation: [`src/pii_model/core/augmentation/indian_address.py`](../src/pii_model/core/augmentation/indian_address.py)

What it generates:

- token-level BIO labels
- English, Hindi, and Hinglish examples
- optional PIN-code presence
- negative examples without address labels

Entity set:

- `ADDRESS_HOUSE`
- `ADDRESS_BUILDING`
- `ADDRESS_STREET`
- `ADDRESS_LANDMARK`
- `ADDRESS_LOCALITY`
- `ADDRESS_CITY`
- `ADDRESS_STATE`
- `ADDRESS_PIN`

Default output:

- `data/generated/indian_address_v1/train.jsonl`
- `data/generated/indian_address_v1/validation.jsonl`
- `data/generated/indian_address_v1/test.jsonl`
- `data/generated/indian_address_v1/report.json`

Run it with:

```bash
make generate-indian-address
```

## 2. Mixed Address Benchmark Dataset

Implementation: [`src/pii_model/core/augmentation/address_benchmark_dataset.py`](../src/pii_model/core/augmentation/address_benchmark_dataset.py)

What it combines:

- synthetic multilingual address examples from `indian_address_v1`
- English address-like rows from `ai4privacy/pii-masking-200k`
- Hindi location supervision from `ai4bharat/naamapadam`
- Hinglish locality supervision from the LinCE Hindi-English NER source
- `CodeMixBench/CodeMixBench` `ner_hineng` fallback when the original LinCE host is unavailable

Default output:

- `data/generated/address_benchmark_v1/train.jsonl`
- `data/generated/address_benchmark_v1/validation.jsonl`
- `data/generated/address_benchmark_v1/test.jsonl`
- `data/generated/address_benchmark_v1/report.json`

Run it with:

```bash
make generate-address-benchmark
```

## 3. Publishing Datasets To Hugging Face

Publish the synthetic dataset:

```bash
HF_USERNAME=mukuls9971 HF_TOKEN=... make hf-publish-indian-address
```

Publish the mixed benchmark dataset:

```bash
HF_USERNAME=mukuls9971 HF_TOKEN=... make hf-publish-address-benchmark
```

These commands create or update:

- `mukuls9971/indian-address-v1`
- `mukuls9971/address-benchmark-v1`

## 4. Future Work

The current implementation is intentionally simple and reproducible. Possible future extensions include:

- richer gazetteers and more address templates
- stronger hard-negative generation for locality and state confusion
- broader multilingual support
- additional dataset cards and richer benchmark diagnostics
