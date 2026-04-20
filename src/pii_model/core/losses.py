"""Loss helpers for token classification training."""

from __future__ import annotations

from collections import Counter

import numpy as np
import torch


def calculate_class_weights(label_sequences, num_classes: int) -> torch.Tensor:
    counter = Counter()
    for labels in label_sequences:
        counter.update(labels)
    total = sum(counter.values())
    weights = np.ones(num_classes, dtype=np.float32)
    for idx in range(num_classes):
        count = counter.get(idx, 0)
        if count > 0:
            weights[idx] = total / (num_classes * count)
    weights /= weights.mean()
    return torch.tensor(weights)
