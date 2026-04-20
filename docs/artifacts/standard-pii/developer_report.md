# Developer Report

## Training Dynamics
- Best F1: `0.9485`
- Best epoch: `4`
- Overfitting detected: `False`
- Plateau detected: `False`

## Throughput
- Train samples/s: `117.77`
- Train runtime: `1181.96`
- Estimated full dataset hours: `0.47`

## AI Improvement Prompt

```text
## PII Model Training Analysis

### Performance Summary
- Best F1: 0.9485
- Best entity: SSN (F1=1.00)
- Worst entity: DOB (F1=0.66)

### Low Performing Entities (F1 < 0.7)
- DOB: F1=0.66, Precision=0.69, Recall=0.64

### Issues Detected
1. Class imbalance: 82476:1 ratio
2. Rare entities with <100 samples: 3

### Error Analysis
- False positives: 1091
- False negatives: 1079
- Top confusion pairs:
  - B-DOB → O: 87
  - I-DOB → O: 460
  - B-PHONENUMBER → O: 1

### Training Efficiency
- Throughput: 117.8 samples/sec
- GPU memory: 5.2 GB
- Estimated full dataset: 0.5 hours

---
Based on this analysis, please suggest improvements for:
1. Improving performance for: DOB
3. Handling class imbalance
```