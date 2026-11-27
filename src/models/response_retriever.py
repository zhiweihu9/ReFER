"""Response-supervised retrieval key encoder for ReFER.

This module learns a compact retrieval embedding from observable query keys
(incident + traffic-state + forecast descriptors). Supervision comes only from
training-set response residual descriptors, so test-time retrieval does not use
future labels.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResponseSupervisedKeyEncoder(nn.Module):
    """Small MLP key encoder used for response-supervised retrieval.

    Input is the standardized observable ReFER retrieval key:
    [static incident key, sr_key_weight * state/forecast descriptor]. Output is
    L2-normalized so retrieval is cosine similarity in the learned space.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 128, embed_dim: int = 64, dropout: float = 0.0):
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.embed_dim = int(embed_dim)
        self.fc1 = nn.Linear(self.input_dim, self.hidden_dim)
        self.dropout = nn.Dropout(float(dropout))
        self.fc2 = nn.Linear(self.hidden_dim, self.embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.fc1(x))
        h = self.dropout(h)
        z = self.fc2(h)
        return F.normalize(z, dim=-1)
