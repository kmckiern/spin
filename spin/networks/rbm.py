from typing import Self

import numpy as np
import torch
from torch.nn import functional as F

from spin.networks._torch import spin_array, spin_tensor, torch_generator


class RBM:
    """Bernoulli restricted Boltzmann machine fitted by CD-k on spin data."""

    def __init__(
        self,
        n_components: int | None = None,
        learning_rate: float = 0.001,
        batch_size: int = 64,
        n_iter: int = 100,
        verbose: bool = False,
        seed: int | None = None,
        k: int = 1,
    ) -> None:
        if k < 1:
            raise ValueError("CD-k requires at least one Gibbs step")
        self.n_components = n_components
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.n_iter = n_iter
        self.verbose = verbose
        self.rng = torch_generator(seed)
        self.k = k
        self.train_loss: list[float] = []

    def _hidden_prob(self, visible: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(F.linear(visible, self.weight, self.hidden_bias))

    def _gibbs(self, visible: torch.Tensor) -> torch.Tensor:
        hidden = torch.bernoulli(self._hidden_prob(visible), generator=self.rng)
        prob = torch.sigmoid(hidden @ self.weight + self.visible_bias)
        return torch.bernoulli(prob, generator=self.rng)

    def _free_energy(self, visible: torch.Tensor) -> torch.Tensor:
        field = F.linear(visible, self.weight, self.hidden_bias)
        return -(visible @ self.visible_bias) - F.softplus(field).sum(dim=1)

    def fit(self, data: np.ndarray) -> Self:
        x = (spin_tensor(data) + 1) / 2
        n_visible = x.shape[1]
        n_hidden = (
            self.n_components
            if self.n_components is not None
            else max(1, n_visible // 2)
        )
        self.weight = 0.01 * torch.randn(n_hidden, n_visible, generator=self.rng)
        self.visible_bias = torch.zeros(n_visible)
        self.hidden_bias = torch.zeros(n_hidden)
        self.train_loss = []
        for epoch in range(self.n_iter):
            order = torch.randperm(len(x), generator=self.rng)
            for indices in order.split(self.batch_size):
                batch = x[indices]
                positive = self._hidden_prob(batch)
                negative = batch
                for _ in range(self.k):
                    negative = self._gibbs(negative)
                hidden = self._hidden_prob(negative)
                rate = self.learning_rate / len(batch)
                self.weight += rate * (positive.T @ batch - hidden.T @ negative)
                self.visible_bias += rate * (batch - negative).sum(dim=0)
                self.hidden_bias += rate * (positive - hidden).sum(dim=0)
            self.train_loss.append(-float(self.score_samples(data).mean()))
            if self.verbose:
                print(epoch, self.train_loss[-1])
        return self

    def score_samples(self, data: np.ndarray) -> np.ndarray:
        """Estimate log pseudo-likelihood with one fixed random bit per example."""
        x = (spin_tensor(data) + 1) / 2
        score_rng = torch_generator(self.rng.initial_seed())
        bits = torch.randint(x.shape[1], (len(x),), generator=score_rng)
        flipped = x.clone()
        rows = torch.arange(len(x))
        flipped[rows, bits] = 1 - x[rows, bits]
        log_prob = F.logsigmoid(self._free_energy(flipped) - self._free_energy(x))
        return (x.shape[1] * log_prob).numpy()

    def sample(self, n: int, n_gibbs: int = 10) -> np.ndarray:
        if n_gibbs < 1:
            raise ValueError("n_gibbs must be positive")
        x = torch.randint(2, (n, len(self.visible_bias)), generator=self.rng).float()
        for _ in range(n_gibbs):
            x = self._gibbs(x)
        return spin_array(x)
