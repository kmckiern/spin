import os
import pickle

import numpy as np

from spin.ensemble import run_mcmc
from spin.networks.gan import GAN
from spin.networks.network import Network
from spin.networks.rbm import RBM
from spin.networks.vae import VAE
from spin.operators import measure_magnetization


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
        model_file: str | os.PathLike[str] | None = None,
        seed: int | None = None,
    ) -> None:
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.J = J
        self.T = T

        self.geometry = configuration.shape if configuration is not None else geometry
        self.configuration = configuration

        self.save_path = save_path

        self.RBM: Network[RBM] | None = None
        self.VAE: Network[VAE] | None = None
        self.GAN: Network[GAN] | None = None

        if model_file is not None:
            self.load_model(model_file)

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

    def generate_rbm(self) -> None:
        if not hasattr(self, "ensemble"):
            raise ValueError("must first load or generate ensemble")

        rbm = Network(self.ensemble, RBM, seed=self.seed)
        rbm.fit()

        self.RBM = rbm

    def generate_vae(self) -> None:
        if not hasattr(self, "ensemble"):
            raise ValueError("must first load or generate ensemble")

        vae = Network(self.ensemble, VAE, seed=self.seed)
        vae.fit()

        self.VAE = vae

    def generate_gan(self) -> None:
        if not hasattr(self, "ensemble"):
            raise ValueError("must first load or generate ensemble")

        gan = Network(self.ensemble, GAN, seed=self.seed)
        gan.fit()
        self.GAN = gan

    def save_model(self, name: str | os.PathLike[str] = "model.pkl") -> None:
        if not os.path.exists(self.save_path):
            os.makedirs(self.save_path)

        file_out = os.path.join(self.save_path, name)
        if os.path.exists(file_out):
            raise ValueError("model with this name already exists")

        with open(file_out, "wb") as f:
            pickle.dump(self, f)

    def load_model(self, name: str | os.PathLike[str] = "model.pkl") -> None:
        if not os.path.exists(name):
            raise ValueError("model does not exist")

        with open(name, "rb") as f:
            obj = pickle.load(f)

        for key in obj.__dict__:
            setattr(self, key, obj.__dict__[key])
