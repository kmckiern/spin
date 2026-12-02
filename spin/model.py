import os
from pathlib import Path
from typing import Any, Self

import numpy as np

from spin.ensemble import run_mcmc
from spin.networks.gan import GAN
from spin.networks.rbm import RBM
from spin.networks.vae import VAE
from spin.operators import (
    measure_heat_capacity,
    measure_magnetic_susceptibility,
    measure_magnetization,
)


class Model:
    """Create, equilibrate, measure, and build network of model"""

    ensemble: np.ndarray
    energies: np.ndarray

    def __init__(
        self,
        J: float = 1,
        T: float = 1,
        geometry: tuple[int, ...] = (16,),
        configuration: np.ndarray | None = None,
        save_path: str | os.PathLike[str] = ".",
        seed: int | None = None,
    ) -> None:
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.J = J
        self.T = T

        self.geometry = configuration.shape if configuration is not None else geometry
        self.configuration = configuration

        self.save_path = save_path

        self.RBM: RBM | None = None
        self.VAE: VAE | None = None
        self.GAN: GAN | None = None

    def random_configuration(self) -> None:
        """Distribute particles according to random configuration"""
        configuration = self.rng.choice([-1, 1], size=self.geometry)
        self.configuration = configuration

    def uniform_configuration(self) -> None:
        """Distribute particles according to uniform configuration"""
        configuration = np.ones(self.geometry)
        self.configuration = configuration

    def generate_ensemble(
        self,
        ensemble_size: int,
        burn_in: int = 256,
        pilot_sweeps: int = 128,
        max_pilot_sweeps: int = 16384,
    ) -> None:
        """Generate configurations after burn-in and energy-based thinning in sweeps."""
        if self.configuration is None:
            self.random_configuration()
        assert self.configuration is not None
        self.ensemble, self.energies = run_mcmc(
            self.J,
            self.T,
            self.configuration,
            ensemble_size,
            self.rng,
            burn_in=burn_in,
            pilot_sweeps=pilot_sweeps,
            max_pilot_sweeps=max_pilot_sweeps,
        )
        self.configuration = self.ensemble[-1].copy()
        self.magnetization = np.array([measure_magnetization(s) for s in self.ensemble])

    def heat_capacity(self) -> float:
        """Heat capacity per spin estimated from the ensemble's energy fluctuations."""
        self._require_ensemble()
        return measure_heat_capacity(self.energies, self.T, self.ensemble[0].size)

    def magnetic_susceptibility(self) -> float:
        """Susceptibility per spin estimated from fluctuations of |M|/N."""
        self._require_ensemble()
        return measure_magnetic_susceptibility(
            self.magnetization, self.T, self.ensemble[0].size
        )

    def _require_ensemble(self) -> np.ndarray:
        if not hasattr(self, "ensemble"):
            raise ValueError("must first load or generate ensemble")
        return self.ensemble

    def generate_rbm(self, **options: Any) -> None:
        """Fit an RBM to the whole ensemble; options go to the RBM constructor."""
        self.RBM = RBM(**{"seed": self.seed, **options}).fit(self._require_ensemble())

    def generate_vae(self, **options: Any) -> None:
        """Fit a VAE to the whole ensemble; options go to the VAE constructor."""
        self.VAE = VAE(**{"seed": self.seed, **options}).fit(self._require_ensemble())

    def generate_gan(self, **options: Any) -> None:
        """Fit a GAN to the whole ensemble; options go to the GAN constructor."""
        self.GAN = GAN(**{"seed": self.seed, **options}).fit(self._require_ensemble())

    def save(self, path: str | os.PathLike[str] | None = None) -> Path:
        """Write parameters and the ensemble to a NumPy .npz file and return its path.

        Defaults to ``save_path/model.npz``. Fitted networks are not saved; refit
        them after loading, which with a seed reproduces them exactly.
        """
        self._require_ensemble()
        file_out = (
            Path(path) if path is not None else Path(self.save_path) / "model.npz"
        )
        if file_out.suffix != ".npz":
            raise ValueError("model files use the .npz extension")
        if file_out.exists():
            raise FileExistsError(f"{file_out} already exists")
        file_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            file_out,
            J=self.J,
            T=self.T,
            geometry=np.array(self.geometry),
            seed=np.array([] if self.seed is None else [self.seed], dtype=np.int64),
            ensemble=self.ensemble,
            energies=self.energies,
            magnetization=self.magnetization,
        )
        return file_out

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> Self:
        """Read a file written by ``save``; ``save_path`` becomes its directory.

        The random generator is re-seeded from the stored seed, so further
        sampling does not continue the original chain's random stream.
        """
        with np.load(path, allow_pickle=False) as data:
            seed = data["seed"]
            model = cls(
                J=float(data["J"]),
                T=float(data["T"]),
                geometry=tuple(int(n) for n in data["geometry"]),
                save_path=Path(path).parent,
                seed=int(seed[0]) if seed.size else None,
            )
            model.ensemble = data["ensemble"]
            model.energies = data["energies"]
            model.magnetization = data["magnetization"]
        model.configuration = model.ensemble[-1].copy()
        return model
