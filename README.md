# PII Model OSS

Open-source training, evaluation, benchmarking, and Hugging Face publishing workflows for PII token classification.

This repository showcases two concrete tracks:

- General PII benchmarking on public datasets such as `ai4privacy/pii-masking-200k`
- Multilingual Indian-address dataset generation and NER benchmarking for English, Hindi, and Hinglish text

## What This Repo Demonstrates

- Config-driven model and dataset composition
- Synthetic dataset generation for Indian-address tagging
- Mixed benchmark construction from public datasets plus synthetic data
- Training, evaluation, benchmarking, report generation, and cross-run comparison
- Publishing datasets, models, and demo assets to Hugging Face

## Quickstart

Requirements:

- Python `3.10+`
- `uv`
- A GPU is recommended for training, but dataset generation and tests run locally

Install the environment:

```bash
make install
```

Generate the synthetic Indian-address dataset:

```bash
make generate-indian-address
```

Generate the mixed address benchmark dataset:

```bash
make generate-address-benchmark
```

Run a standard PII training profile:

```bash
make train PROFILE=configs/presets/xlm-roberta-standard-pii-target-max128.yaml
make evaluate PROFILE=configs/presets/xlm-roberta-standard-pii-target-max128.yaml
make benchmark PROFILE=configs/presets/xlm-roberta-standard-pii-target-max128.yaml
```

Run the Indian-address benchmark profile:

```bash
make train PROFILE=configs/presets/muril-address-benchmark-v1.yaml
make evaluate PROFILE=configs/presets/muril-address-benchmark-v1.yaml
make benchmark PROFILE=configs/presets/muril-address-benchmark-v1.yaml
```

## General PII Workflow

The general PII track uses the shared training pipeline against public datasets such as `ai4privacy/pii-masking-200k` and `conll2003`.

Representative public result:

- Published model: [`mukuls9971/xlm-roberta-base-standard-pii-en`](https://huggingface.co/mukuls9971/xlm-roberta-base-standard-pii-en)
- Curated benchmark report: [docs/reports/standard-pii-benchmark.md](docs/reports/standard-pii-benchmark.md)

## Indian-Address Workflow

The address track starts from a synthetic Indian-address generator and then builds a mixed benchmark dataset using:

- synthetic multilingual address examples
- `ai4privacy/pii-masking-200k`
- `ai4bharat/naamapadam`
- LinCE Hindi-English NER data, with `CodeMixBench/CodeMixBench` `ner_hineng` as a held-out fallback when needed

Representative public result:

- Published model: [`mukuls9971/muril-indian-address-ner-v1`](https://huggingface.co/mukuls9971/muril-indian-address-ner-v1)
- Curated benchmark report: [docs/reports/indian-address-benchmark.md](docs/reports/indian-address-benchmark.md)

## Published Hugging Face Assets

Current public assets:

- Baseline DeBERTa PII model: [`mukuls9971/pii-deberta-v3-xsmall`](https://huggingface.co/mukuls9971/pii-deberta-v3-xsmall)
- XLM-R standard PII model: [`mukuls9971/xlm-roberta-base-standard-pii-en`](https://huggingface.co/mukuls9971/xlm-roberta-base-standard-pii-en)
- MuRIL Indian-address model: [`mukuls9971/muril-indian-address-ner-v1`](https://huggingface.co/mukuls9971/muril-indian-address-ner-v1)
- Demo Space: [`mukuls9971/pii-detection-demo`](https://huggingface.co/spaces/mukuls9971/pii-detection-demo)

The Space is a lightweight demo for the public PII model and is referenced again in the deployment section below.

## Public Assets Used

### Base Models

- [`microsoft/deberta-v3-xsmall`](https://huggingface.co/microsoft/deberta-v3-xsmall): compact English-first baseline for public PII tagging
- [`answerdotai/ModernBERT-base`](https://huggingface.co/answerdotai/ModernBERT-base): modern encoder baseline for experimentation
- [`FacebookAI/xlm-roberta-base`](https://huggingface.co/FacebookAI/xlm-roberta-base): multilingual backbone used for the standard PII benchmark
- [`google/muril-base-cased`](https://huggingface.co/google/muril-base-cased): multilingual Indian-language backbone used for the address benchmark
- [`l3cube-pune/hing-bert`](https://huggingface.co/l3cube-pune/hing-bert): Hinglish-specialized baseline used in address benchmarking

### Datasets And Sources

- [`ai4privacy/pii-masking-200k`](https://huggingface.co/datasets/ai4privacy/pii-masking-200k): primary general PII benchmark dataset
- [`conll2003`](https://huggingface.co/datasets/conll2003): standard NER baseline dataset supported by the shared loader
- [`ai4bharat/naamapadam`](https://huggingface.co/datasets/ai4bharat/naamapadam): Hindi NER supervision mapped into address labels
- LinCE Hindi-English NER source: used for Hinglish locality supervision in the benchmark pipeline
- [`CodeMixBench/CodeMixBench`](https://huggingface.co/datasets/CodeMixBench/CodeMixBench): `ner_hineng` fallback used when the original LinCE host is unavailable

All third-party models and datasets remain under their original upstream licenses and terms. This repository does not relicense them.

## Validation Results

### General PII Detection (XLM-RoBERTa, 13 entity types)

Fine-tuned `FacebookAI/xlm-roberta-base` on `ai4privacy/pii-masking-200k` across 13 PII entity types.

| Metric | Score |
|--------|-------|
| Precision | 0.9445 |
| Recall | 0.9524 |
| F1 | **0.9485** |

Strong entities: SSN (0.996), Email (0.994), Username (0.982), Phone (0.972). Remaining weak spot: DOB (0.664 — format fragmentation).

### Indian Address NER (MuRIL, 8-component schema)

Fine-tuned `google/muril-base-cased` on a synthetic Indian address corpus (26,728 examples across Devanagari, English, Hinglish). Schema: HOUSE, BUILDING, STREET, LANDMARK, LOCALITY, CITY, STATE, PIN (optional).

| Metric | Score |
|--------|-------|
| Token F1 | 0.815 |
| Span F1 | **0.909** |
| PIN-present recall | 1.000 |
| No-PIN recall | 0.896 |

MuRIL significantly outperformed HingBERT (span F1 0.750).

## Reports And Benchmark Highlights

Curated GitHub artifacts live under [`docs/artifacts`](docs/artifacts) and the benchmark narratives live under [`docs/reports`](docs/reports).

Included local artifacts:

- selected `metrics.json` snapshots
- selected `MODEL_CARD.md` and `DATASET_CARD.md`
- concise developer and analysis reports
- training curves for representative runs

Large datasets and model weights are published to Hugging Face instead of being committed to GitHub.

## Dataset And Model Publication

Generate datasets locally:

```bash
make generate-indian-address
make generate-address-benchmark
```

Publish datasets to Hugging Face:

```bash
HF_USERNAME=mukuls9971 HF_TOKEN=... make hf-publish-indian-address
HF_USERNAME=mukuls9971 HF_TOKEN=... make hf-publish-address-benchmark
```

Target dataset repos:

- [`mukuls9971/indian-address-v1`](https://huggingface.co/datasets/mukuls9971/indian-address-v1)
- [`mukuls9971/address-benchmark-v1`](https://huggingface.co/datasets/mukuls9971/address-benchmark-v1)

Publish model and Space assets:

```bash
HF_USERNAME=mukuls9971 HF_TOKEN=... MODEL_REPO=pii-deberta-v3-xsmall SPACE_REPO=pii-detection-demo MODEL_DIR=/path/to/export make hf-publish-model-space
```

The existing public demo Space is [`mukuls9971/pii-detection-demo`](https://huggingface.co/spaces/mukuls9971/pii-detection-demo).

## Remote Training

Remote training support is kept as an opt-in advanced workflow. Provider-specific values are environment-driven and should be set explicitly before using the `remote-*` targets.

## Open License And Community Support

This repository is released under the MIT License. Anyone may use the codebase and the original research content in this repository for any purpose under that license.

Important boundary:

- code and original repository documentation are MIT-licensed
- third-party datasets, models, and upstream assets keep their original licenses

Need help? Reach out at `mukul9971@gmail.com`.
