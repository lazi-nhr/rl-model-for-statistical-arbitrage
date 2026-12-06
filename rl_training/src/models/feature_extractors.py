"""
Custom feature extractors for SB3 policies.

CNNFeatureExtractor reshapes the flat observation back into
(n_features, lookback) and processes it with 1D convolutions,
preserving temporal structure that MLP would destroy.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class CNNFeatureExtractor(BaseFeaturesExtractor):
    """
    1-D CNN that operates on the market-feature portion of the observation.

    The full observation is:
        [market_features (n_features * lookback) | position (3) | pair_id (n_pairs)]

    The CNN processes the market block as shape (batch, n_features, lookback),
    then concatenates the resulting embedding with position + pair_id.

    Parameters
    ----------
    observation_space : spaces.Box
        Full flat observation space.
    n_features : int
        Number of market features per timestep.
    lookback : int
        Lookback window length (temporal axis).
    n_pairs : int
        Number of pairs (for pair-identity one-hot).
    features_dim : int
        Output dimension of the feature extractor.
    """

    def __init__(
        self,
        observation_space: spaces.Box,
        n_features: int,
        lookback: int,
        n_pairs: int,
        features_dim: int = 128,
    ):
        super().__init__(observation_space, features_dim)

        self.n_features = n_features
        self.lookback = lookback
        self.n_pairs = n_pairs
        self.market_dim = n_features * lookback
        self.position_dim = 3
        self.pair_id_dim = n_pairs
        self.extra_dim = self.position_dim + self.pair_id_dim

        # 1-D CNN: input channels = n_features, temporal axis = lookback
        self.cnn = nn.Sequential(
            nn.Conv1d(n_features, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),   # → (batch, 32, 1)
            nn.Flatten(),              # → (batch, 32)
        )

        # Final projection: CNN output + position + pair_id → features_dim
        cnn_out_dim = 32
        self.fc = nn.Sequential(
            nn.Linear(cnn_out_dim + self.extra_dim, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        # Split observation
        market_flat = observations[:, : self.market_dim]
        extra = observations[:, self.market_dim :]   # position + pair_id

        # Reshape market features → (batch, n_features, lookback)
        market = market_flat.view(-1, self.n_features, self.lookback)

        cnn_out = self.cnn(market)
        combined = torch.cat([cnn_out, extra], dim=1)
        return self.fc(combined)
