import os

import gradio as gr
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline


def resolve_model_id() -> str:
    explicit = os.environ.get("PII_MODEL_ID")
    if explicit:
        return explicit
    username = os.environ.get("HF_USERNAME")
    repo = os.environ.get("HF_MODEL_REPO")
    if username and repo:
        return f"{username}/{repo}"
    raise RuntimeError(
        "Set PII_MODEL_ID or both HF_USERNAME and HF_MODEL_REPO "
        "before starting the demo."
    )


MODEL_ID = resolve_model_id()

print(f"Loading model: {MODEL_ID}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForTokenClassification.from_pretrained(MODEL_ID)

# Create NER pipeline
# 'aggregation_strategy' helps group B- and I- tags into single entities
pii_pipeline = pipeline(
    "ner",
    model=model,
    tokenizer=tokenizer,
    aggregation_strategy="simple",
    device=0 if torch.cuda.is_available() else -1,
)


def detect_pii(text):
    if not text.strip():
        return text, []

    results = pii_pipeline(text)

    # Format for Gradio's HighlightedText component
    # Gradio expects list of (word, label) tuples
    entities = []
    last_idx = 0

    for entity in results:
        start = entity["start"]
        end = entity["end"]
        label = entity["entity_group"]

        # Add non-entity text
        if start > last_idx:
            entities.append((text[last_idx:start], None))

        # Add entity
        entities.append((text[start:end], label))
        last_idx = end

    # Add remaining text
    if last_idx < len(text):
        entities.append((text[last_idx:], None))

    return entities


# UI Design
title = "PII Detection Demo"
description = (
    "Interactive demo for a published PII token-classification model. "
    "Enter text below to identify entities such as names, emails, phone numbers, "
    "addresses, and related spans."
)

examples = [
    [
        "My name is John Doe and you can reach me at "
        "john.doe@example.com or call 555-0199."
    ],
    ["The patient, Sarah Smith, was born on 1985-05-12. Her SSN is 123-45-6789."],
    [
        "Please send the invoice to 123 Main St, Springfield or payment "
        "via Bitcoin at 1BvBMSEYstWetqTFn5Au4m4GFg7xJaNVN2."
    ],
]

demo = gr.Interface(
    fn=detect_pii,
    inputs=gr.Textbox(
        lines=5, label="Input Text", placeholder="Enter text to scan for PII..."
    ),
    outputs=gr.HighlightedText(label="Detected PII"),
    title=title,
    description=description,
    examples=examples,
    theme="soft",
)

if __name__ == "__main__":
    demo.launch()
