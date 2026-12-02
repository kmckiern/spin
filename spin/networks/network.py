from collections.abc import Callable, Sequence
from itertools import product
from typing import Protocol

import numpy as np


class _Estimator(Protocol):
    train_loss: list[float]

    def fit(self, data: np.ndarray, /) -> object: ...
    def score_samples(self, data: np.ndarray, /) -> np.ndarray: ...
    def sample(self, n: int, /) -> np.ndarray: ...


class Network[M: _Estimator]:
    """Fit on a seeded split and retain the highest mean validation score."""

    def __init__(
        self,
        data: np.ndarray,
        model_class: Callable[..., M],
        n_hidden: int | None = None,
        batch_size: Sequence[int] = (64,),
        learning_rate: Sequence[float] = (0.001,),
        n_epochs: Sequence[int] = (100,),
        train_percent: float = 0.6,
        verbose: bool = False,
        seed: int | None = None,
    ) -> None:
        if data.ndim < 2 or data.size == 0:
            raise ValueError("expected an ensemble of configurations")
        data = data.reshape(len(data), -1)
        self.n_visible = data.shape[1]
        self.n_hidden = max(1, self.n_visible // 2) if n_hidden is None else n_hidden
        n_train = int(train_percent * len(data))
        n_test = (len(data) - n_train) // 2
        if n_train < 1 or n_test < 1:
            raise ValueError("each of the three splits needs at least one sample")
        indices = np.random.default_rng(seed).permutation(len(data))
        self.train, self.test, self.valid = np.split(
            data[indices], [n_train, n_train + n_test]
        )

        self.model_class = model_class
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.n_epochs = n_epochs
        self.verbose = verbose
        self.seed = seed

    def _fit(self, batch: int, rate: float, epochs: int) -> tuple[dict[str, float], M]:
        model = self.model_class(
            n_components=self.n_hidden,
            batch_size=batch,
            learning_rate=rate,
            n_iter=epochs,
            verbose=self.verbose,
            seed=self.seed,
        )
        model.fit(self.train)
        scores = {
            name: float(model.score_samples(split).mean())
            for name, split in (
                ("train", self.train),
                ("valid", self.valid),
                ("test", self.test),
            )
        }
        return scores, model

    def fit(self) -> None:
        candidates = product(self.batch_size, self.learning_rate, self.n_epochs)
        self.scores, self.model = max(
            (self._fit(*params) for params in candidates),
            key=lambda result: result[0]["valid"],
        )
