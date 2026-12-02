from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.figure import Figure

if TYPE_CHECKING:
    from spin.model import Model


def _save(fig: Figure, directory: Path, filename: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(directory / filename, dpi=200)
    plt.close(fig)


def plot_ensemble(model: "Model") -> None:
    """Plot spin configurations and observables with their marginals."""
    n_samples = len(model.ensemble)
    configurations = model.ensemble.reshape(n_samples, -1)
    n_spin = configurations.shape[1]
    fig, axs = plt.subplots(3, 2, gridspec_kw={"width_ratios": [3, 1]})
    ax, marginal = axs[0]
    sns.heatmap(configurations.T, cbar=False, cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    sns.barplot(
        x=configurations.sum(axis=0),
        y=np.arange(n_spin),
        color="k",
        orient="h",
        errorbar=None,
        ax=marginal,
    )
    marginal.set_ylim(n_spin - 0.5, -0.5)
    marginal.set_yticks([0, n_spin - 1], labels=["0", str(n_spin - 1)])
    ax.set_ylabel("configurations")
    ax.set_yticks([])

    samples = np.arange(1, n_samples + 1)
    for (ax, marginal), values, label in zip(
        axs[1:],
        (model.energies, model.magnetization),
        ("energy per spin", "|magnetization|"),
        strict=True,
    ):
        sns.lineplot(x=samples, y=values, estimator=None, color="k", ax=ax)
        sns.histplot(y=values, color="k", ax=marginal)
        ax.set_xlim(0.5, n_samples + 0.5)
        ax.set_ylabel(label)
        marginal.set_ylim(ax.get_ylim())
        marginal.set_yticks([])

    for ax, marginal in axs:
        ax.set_xticks([])
        marginal.set_xticks([])
        marginal.set_xlabel("")
    axs[-1, 0].set_xticks([1, n_samples] if n_samples > 1 else [1])
    axs[-1, 0].set_xlabel("MC sample")
    _save(fig, Path(model.save_path), "ensemble.png")


def plot_rbm(model: "Model") -> None:
    """Plot the fitted RBM's hidden-by-visible weight matrix."""
    if model.RBM is None:
        raise ValueError("must first fit the RBM")
    weights = model.RBM.model.weight.numpy()
    fig, ax = plt.subplots()
    limit = np.max(np.abs(weights))
    sns.heatmap(weights, cmap="coolwarm", vmin=-limit, vmax=limit, ax=ax)
    ax.set_xlabel("visible")
    ax.set_ylabel("hidden")
    for axis, size in ((ax.xaxis, weights.shape[1]), (ax.yaxis, weights.shape[0])):
        axis.set_ticks([0, size], labels=["0", str(size)])
    _save(fig, Path(model.save_path), "rbm.png")


def plot_train(model: "Model", n_type: str = "VAE") -> None:
    """Plot the selected network's training loss by epoch."""
    losses = {
        "RBM": "negative log pseudo-likelihood",
        "VAE": "negative ELBO",
        "GAN": "penalized critic loss",
    }
    if n_type not in losses:
        raise ValueError(f"unknown network: {n_type}")
    network = getattr(model, n_type)
    if network is None:
        raise ValueError(f"must first fit the {n_type}")
    trained = network.model
    fig, ax = plt.subplots()
    ax.plot(
        range(1, len(trained.train_loss) + 1),
        trained.train_loss,
        label=f"learning rate {trained.learning_rate}, batch {trained.batch_size}",
    )
    ax.legend()
    ax.set_xlabel("epoch")
    ax.set_ylabel(losses[n_type])
    _save(fig, Path(model.save_path), n_type + "_opt.png")
