from pathlib import Path

import numpy as np

from spin.model import Model
from spin.plot import plot_ensemble, plot_rbm

SAMPLES = Path(__file__).resolve().parents[1] / "samples"


def gen_samples(j: float, temp: float, geo: tuple[int, ...], n_samples: int) -> None:
    temperature = f"{temp:.2f}".replace(".", "p")
    geometry = "x".join(map(str, geo))
    directory = SAMPLES / f"{temperature}_{geometry}_{n_samples}"
    filename = directory / "model.pkl"
    if filename.exists():
        return

    model = Model(J=j, T=temp, geometry=geo, seed=2026)
    model.generate_ensemble(n_samples)
    model.generate_rbm()
    directory.mkdir(parents=True, exist_ok=True)
    model.save_model(filename)
    model.save_path = directory
    plot_ensemble(model)
    plot_rbm(model)


if __name__ == "__main__":
    # Scan temperatures above and below the square lattice critical point.
    tc = 2 / np.log(1 + np.sqrt(2))
    for offset in range(9, -11, -1):
        gen_samples(1, tc + offset / 10, (7, 7), 5000)
