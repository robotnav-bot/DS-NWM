"""Gradient-reversal probe for domain-adversarial position/environment invariance.

Ported from NOW/models/probe.py.  Attaches to an intermediate feature of a
CDiT transformer block via a forward hook.  The Gradient Reversal Layer (GRL)
pushes the backbone to produce representations that are *uninformative* about
absolute position and environment identity.

For CDiT, intermediate features have shape (N, num_patches, hidden_size).
The caller is responsible for pooling patches to (N, hidden_size) before
passing to LocationProbe.forward().
"""

import torch
import torch.nn as nn
from torch.autograd import Function


class GradientReversalLayer(Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None


def grl(x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    """Apply gradient reversal with strength *alpha*."""
    return GradientReversalLayer.apply(x, alpha)


class LocationProbe(nn.Module):
    """Adversarial probe that predicts (x, y) position and environment id.

    A Gradient Reversal Layer sits between the feature and the probe network
    so that, during back-propagation, the backbone is pushed to produce
    representations that are *uninformative* about location and environment
    (domain-adversarial invariance).

    Args:
        feature_dim: dimensionality of the pooled feature vector fed to the probe.
                     For CDiT this equals ``hidden_size`` of the hooked block.
        num_envs:    number of distinct environments / scenes.
    """

    def __init__(self, feature_dim: int, num_envs: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
        )
        self.pos_head = nn.Linear(128, 2)        # predicts (x, y) world coordinates
        self.env_head = nn.Linear(128, num_envs)  # predicts environment class logits

    def forward(self, x: torch.Tensor, alpha: float = 1.0):
        """
        Args:
            x:     pooled feature vector, shape (N, feature_dim).
            alpha: GRL reversal strength (>= 0); 0 = no reversal, 1 = full reversal.

        Returns:
            pos_pred: (N, 2)        - predicted (x, y) in world coordinates.
            env_pred: (N, num_envs) - raw logits for environment classification.
        """
        x_rev = grl(x, alpha)
        feat = self.net(x_rev)
        return self.pos_head(feat), self.env_head(feat)
