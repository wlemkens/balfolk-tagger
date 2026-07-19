"""Stage 1 MLP classifier head, shared by train_mlp.py (training) and predict.py
(inference). Trained on cached features — a nonlinear upgrade over the Stage 0
LogisticRegression, same inputs.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class MLPHead(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, hidden: int = 512, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def mlp_proba(artifact: dict, X: np.ndarray) -> np.ndarray:
    """Raw features (n, D) -> class probabilities (n, n_classes), on CPU."""
    Xs = (X - artifact["mean"]) / artifact["std"]
    net = MLPHead(artifact["in_dim"], len(artifact["classes"]),
                  artifact["hidden"], artifact["dropout"])
    net.load_state_dict(artifact["state_dict"])
    net.eval()
    with torch.no_grad():
        logits = net(torch.from_numpy(Xs.astype(np.float32)))
        return torch.softmax(logits, dim=1).numpy()
