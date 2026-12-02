from typing import Self

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from spin.networks._torch import seeded_layers, spin_array, spin_tensor, torch_generator


class VAE(nn.Module):
    """Variational autoencoder with a diagonal Gaussian latent and Bernoulli decoder."""

    def __init__(
        self,
        n_components: int | None = None,
        learning_rate: float = 0.001,
        batch_size: int = 64,
        n_iter: int = 100,
        verbose: bool = False,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.n_components = n_components
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.n_iter = n_iter
        self.verbose = verbose
        self.rng = torch_generator(seed)
        self.train_loss: list[float] = []

    def _elbo(self, x: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
        mean, log_var = self.encoder(x).chunk(2, dim=1)
        noise = torch.randn(mean.shape, generator=rng)
        logits = self.decoder(mean + noise * torch.exp(0.5 * log_var))
        nll = F.binary_cross_entropy_with_logits(logits, x, reduction="none").sum(dim=1)
        kl = 0.5 * (mean.square() + log_var.exp() - 1 - log_var).sum(dim=1)
        return -nll - kl

    def fit(self, data: np.ndarray) -> Self:
        x = (spin_tensor(data) + 1) / 2
        visible = x.shape[1]
        self.latent = (
            self.n_components if self.n_components is not None else max(1, visible // 2)
        )
        width = max(16, self.latent)
        with seeded_layers(self.rng):
            self.encoder = nn.Sequential(
                nn.Linear(visible, width), nn.ReLU(), nn.Linear(width, 2 * self.latent)
            )
            self.decoder = nn.Sequential(
                nn.Linear(self.latent, width), nn.ReLU(), nn.Linear(width, visible)
            )
        optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate)
        self.train_loss = []
        for epoch in range(self.n_iter):
            loss_sum = 0.0
            for indices in torch.randperm(len(x), generator=self.rng).split(
                self.batch_size
            ):
                loss = -self._elbo(x[indices], self.rng).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                loss_sum += loss.item() * len(indices)
            self.train_loss.append(loss_sum / len(x))
            if self.verbose:
                print(epoch, self.train_loss[-1])
        return self

    @torch.no_grad()
    def score_samples(self, data: np.ndarray) -> np.ndarray:
        """One-draw Monte Carlo ELBO per example, using common noise across fits."""
        x = (spin_tensor(data) + 1) / 2
        return self._elbo(x, torch_generator(self.rng.initial_seed())).numpy()

    @torch.no_grad()
    def sample(self, n: int) -> np.ndarray:
        z = torch.randn(n, self.latent, generator=self.rng)
        probs = self.decoder(z).sigmoid()
        return spin_array(torch.bernoulli(probs, generator=self.rng))
