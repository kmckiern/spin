import itertools
from collections.abc import Callable, Iterable, Sequence
from typing import Protocol

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.model_selection import train_test_split


class _Estimator(Protocol):
    def fit(self, data: np.ndarray, /) -> object: ...
    def score_samples(self, data: np.ndarray, /) -> np.ndarray | list[float]: ...


class Network(BaseEstimator):
    def __init__(
        self,
        data: np.ndarray,
        model_class: Callable[..., _Estimator],
        n_hidden: int | None = None,
        batch_size: Sequence[int] | None = None,
        learning_rate: Sequence[float] | None = None,
        n_epochs: Sequence[int] | None = None,
        train_percent: float = 0.6,
        verbose: bool = False,
    ) -> None:

        # avoid mutable defaults
        if batch_size is None:
            batch_size = [64]
        if learning_rate is None:
            learning_rate = [0.001]
        if n_epochs is None:
            n_epochs = [100]

        # reshape data
        if data.ndim == 3:
            n_samples, n_row, n_col = data.shape
            self.n_visible = n_row * n_col
            data = data.reshape(n_samples, self.n_visible)
        elif data.ndim == 2:
            self.n_visible = data.shape[1]

        # split data
        self.train, test_valid = train_test_split(data, train_size=train_percent)
        self.test, self.valid = train_test_split(test_valid, train_size=0.5)

        # learning parameters
        self.hyperparameters: dict[str, Sequence[float]] = {
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "n_iter": n_epochs,
        }
        if (len(learning_rate) > 1) or (len(batch_size) > 1) or (len(n_epochs) > 1):
            self.optimize = True
        else:
            self.optimize = False

        if n_hidden is None:
            self.n_hidden = int(self.n_visible * 0.5)
        else:
            self.n_hidden = n_hidden

        self.model_class = model_class

        # extra
        self.verbose = verbose

    def _fit(self, sub_dict: dict[str, float]) -> tuple[dict[str, float], _Estimator]:
        model = self.model_class(
            n_components=self.n_hidden, verbose=self.verbose, **sub_dict
        )
        model.fit(self.train)

        scores = {}
        scores["train"] = np.sum(model.score_samples(self.train))
        scores["valid"] = np.sum(model.score_samples(self.valid))
        scores["test"] = np.sum(model.score_samples(self.test))

        return scores, model

    def _optimize_hyperparameters(
        self, hyper_ps: Sequence[str], combs: Iterable[tuple[float, ...]]
    ) -> None:
        hyper_scores = {}
        for c in combs:
            sub_dict = dict(zip(hyper_ps, c, strict=True))
            scores, model = self._fit(sub_dict)
            hyper_scores[scores["valid"]] = (scores, model)

        best_score = min(hyper_scores.keys())
        self.scores, self.model = hyper_scores[best_score]

    def fit(self) -> None:
        hyper_ps = sorted(self.hyperparameters)
        combs = list(
            itertools.product(*(self.hyperparameters[name] for name in hyper_ps))
        )

        if self.optimize:
            self._optimize_hyperparameters(hyper_ps, combs)
        else:
            sub_dict = dict(zip(hyper_ps, combs[0], strict=True))
            self.scores, self.model = self._fit(sub_dict)
