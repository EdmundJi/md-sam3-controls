"""Output gate for SAM3: a linear layer that decides whether a tracked mask is shown (Section 3.3 of the paper)."""
import cv2
import numpy as np
import torch

FEATURE_SCALE = 10.0
PROMPT_COPIES = 20
WEIGHT_DECAY = 1e-3
MIN_MASK_SHARE = 0.001
BACKGROUND = 0


def mask_descriptor(feature_map, mask):
    """Unit-length mean of a (channels, height, width) feature map inside a boolean mask; None if the mask is too small."""
    small = cv2.resize(mask.astype(np.float32), feature_map.shape[:0:-1], interpolation=cv2.INTER_AREA)
    if small.sum() < 1.0:
        return None
    mean = (feature_map * small).sum((1, 2)) / small.sum()
    return mean / (np.linalg.norm(mean) + 1e-8)


def fit_linear_layer(descriptors, classes, n_classes):
    x = torch.tensor(np.stack(descriptors), dtype=torch.float32) * FEATURE_SCALE
    y = torch.tensor(classes)
    counts = torch.bincount(y, minlength=n_classes).float()
    balanced = counts.sum() / (counts.clamp(min=1) * (counts > 0).sum())
    class_weights = torch.where(counts > 0, balanced, torch.zeros_like(counts))
    layer = torch.nn.Linear(x.shape[1], n_classes)
    optimizer = torch.optim.LBFGS(layer.parameters(), max_iter=300)

    def loss():
        optimizer.zero_grad()
        value = torch.nn.functional.cross_entropy(layer(x), y, weight=class_weights) + WEIGHT_DECAY * layer.weight.pow(2).sum()
        value.backward()
        return value

    optimizer.step(loss)
    return layer.weight.detach().numpy(), layer.bias.detach().numpy()


class OutputGate:
    """One gate per video. Classes are numbered from 1; 0 is the background (false detections on the labelled surgeries)."""

    def __init__(self, descriptors, classes, n_instruments, threshold=0.1, seed=0):
        self.labelled = list(descriptors), list(classes)
        self.n_classes, self.threshold, self.seed = 1 + n_instruments, threshold, seed
        self.prompted = {}

    def add_prompts(self, descriptor_of_class):
        """Call when classes appear for the first time, with the descriptors of their prompt masks."""
        self.prompted.update(descriptor_of_class)
        x, y = list(self.labelled[0]), list(self.labelled[1])
        for c, descriptor in self.prompted.items():
            if descriptor is not None:
                x += [descriptor] * PROMPT_COPIES
                y += [c] * PROMPT_COPIES
        torch.manual_seed(self.seed)
        self.weight, self.bias = fit_linear_layer(x, y, self.n_classes)

    def probabilities(self, descriptor):
        logits = self.weight @ (descriptor * FEATURE_SCALE) + self.bias
        possible = np.isin(np.arange(self.n_classes), [BACKGROUND, *self.prompted])
        exponentials = np.exp(np.where(possible, logits - logits[possible].max(), -np.inf))
        return exponentials / exponentials.sum()

    def shows(self, c, mask, feature_map):
        if mask.mean() <= MIN_MASK_SHARE:
            return True
        descriptor = mask_descriptor(feature_map, mask)
        return descriptor is None or self.probabilities(descriptor)[c] >= self.threshold


def presence_score(object_logit):
    """2 sigmoid(s) - 1, SAM3's own confidence that the object is in view."""
    return 2 / (1 + np.exp(-object_logit)) - 1


def label_map(masks, scores, shown, shape):
    """Overlapping pixels go to the shown class with the higher presence score."""
    labels, best = np.zeros(shape, np.uint8), np.full(shape, -1.0, np.float32)
    for c, mask in masks.items():
        if c in shown:
            wins = mask & (scores[c] > best)
            labels[wins], best[wins] = c, scores[c]
    return labels
