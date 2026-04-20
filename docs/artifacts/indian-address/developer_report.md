# Developer Report

## Training Dynamics
- Best F1: `0.815`
- Best epoch: `4`
- Overfitting detected: `False`
- Plateau detected: `False`

## Throughput
- Train samples/s: `96.33`
- Train runtime: `1109.82`
- Estimated full dataset hours: `0.58`

## AI Improvement Prompt

```text
## PII Model Training Analysis

### Performance Summary
- Best F1: 0.8150
- Best entity: ADDRESS_LANDMARK (F1=1.00)
- Worst entity: ADDRESS_LOCALITY (F1=0.77)

### Issues Detected
1. Class imbalance: 201:1 ratio

### Error Analysis
- False positives: 7110
- False negatives: 852
- Top confusion pairs:
  - O → I-ADDRESS_LOCALITY: 3233
  - O → I-ADDRESS_CITY: 14
  - O → B-ADDRESS_LOCALITY: 3456

### Training Efficiency
- Throughput: 96.3 samples/sec
- GPU memory: 4.5 GB
- Estimated full dataset: 0.6 hours

---
Based on this analysis, please suggest improvements for:
3. Handling class imbalance
```