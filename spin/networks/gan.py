from typing import Self

import numpy as np
import torch
from torch import nn

from spin.networks._torch import seeded_layers, spin_array, spin_tensor, torch_generator


class GAN(nn.Module):
    """Wasserstein GAN with gradient penalty on interpolated spin configurations."""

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
        self.n_critic = 5
        self.penalty_weight = 10.0
        self.train_loss: list[float] = []

    def _generate(self, n: int) -> torch.Tensor:
        noise = torch.randn(n, self.latent, generator=self.rng)
        return self.generator(noise)

    def _gradient_penalty(self, real: torch.Tensor, fake: torch.Tensor) -> torch.Tensor:
        alpha = torch.rand(len(real), 1, generator=self.rng)
        mixed = (alpha * real + (1 - alpha) * fake).requires_grad_()
        (gradient,) = torch.autograd.grad(
            self.critic(mixed).sum(), mixed, create_graph=True
        )
        return (gradient.norm(2, dim=1) - 1).square().mean()

    def fit(self, data: np.ndarray) -> Self:
        """Fit both networks and record the mean penalized critic loss each epoch."""
        x = spin_tensor(data)
        visible = x.shape[1]
        self.latent = (
            self.n_components if self.n_components is not None else max(1, visible // 2)
        )
        width = max(32, self.latent)
        with seeded_layers(self.rng):
            self.generator = nn.Sequential(
                nn.Linear(self.latent, width),
                nn.LeakyReLU(0.2),
                nn.Linear(width, visible),
                nn.Tanh(),
            )
            self.critic = nn.Sequential(
                nn.Linear(visible, width), nn.LeakyReLU(0.2), nn.Linear(width, 1)
            )
        critic_opt = torch.optim.Adam(
            self.critic.parameters(), lr=self.learning_rate, betas=(0.0, 0.9)
        )
        gen_opt = torch.optim.Adam(
            self.generator.parameters(), lr=self.learning_rate, betas=(0.0, 0.9)
        )
        self.train_loss = []
        for epoch in range(self.n_iter):
            loss_sum = 0.0
            for start in range(0, len(x), self.batch_size):
                size = min(self.batch_size, len(x) - start)
                for _ in range(self.n_critic):
                    indices = torch.randint(len(x), (size,), generator=self.rng)
                    real = x[indices]
                    with torch.no_grad():
                        fake = self._generate(size)
                    loss = (
                        self.critic(fake).mean()
                        - self.critic(real).mean()
                        + self.penalty_weight * self._gradient_penalty(real, fake)
                    )
                    critic_opt.zero_grad()
                    loss.backward()
                    critic_opt.step()
                    loss_sum += loss.item() * size
                self.critic.requires_grad_(False)
                gen_opt.zero_grad()
                gen_loss = -self.critic(self._generate(size)).mean()
                gen_loss.backward()
                gen_opt.step()
                self.critic.requires_grad_(True)
            self.train_loss.append(loss_sum / (self.n_critic * len(x)))
            if self.verbose:
                print(epoch, self.train_loss[-1])
        return self

    @torch.no_grad()
    def critic_values(self, data: np.ndarray) -> np.ndarray:
        """Critic value per configuration; higher means more like the training data.

        The scale is arbitrary per fit, so values from different GANs are not
        comparable.
        """
        return self.critic(spin_tensor(data)).squeeze(1).numpy()

    @torch.no_grad()
    def sample(self, n: int) -> np.ndarray:
        return spin_array((self._generate(n) >= 0).to(torch.int8))
