import os
import pickle
from typing import cast

import numpy as np
from sklearn.neural_network import BernoulliRBM

from spin.ensemble import run_mcmc
from spin.networks.network import Network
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
        geometry: tuple[int, ...] = (1,),
        configuration: np.ndarray | None = None,
        save_path: str | os.PathLike[str] = ".",
        model_file: str | os.PathLike[str] | None = None,
    ) -> None:
        self.J = J
        self.T = T

        self.geometry = geometry
        self.configuration = configuration

        self.save_path = save_path

        if model_file is not None:
            self.load_model(model_file)

        self.RBM: Network | None = None
        self.VAE: Network | None = None

    def random_configuration(self) -> None:
        """Distribute particles according to random configuration"""
        configuration = np.random.choice([-1, 1], size=self.geometry)
        self.configuration = configuration

    def uniform_configuration(self) -> None:
        """Distribute particles according to uniform configuration"""
        configuration = np.ones(self.geometry)
        self.configuration = configuration

    def generate_ensemble(
        self,
        ensemble_size: int,
        eq: bool = True,
        autocorrelation_threshold: float = 0.1,
    ) -> None:
        """Equilibrate configuration to T and run MCMC until ensemble_size is reached"""
        if self.configuration is None:
            self.random_configuration()

        configuration = cast(np.ndarray, self.configuration)
        if eq:
            configuration = self.configuration = run_mcmc(self.J, self.T, configuration)

        self.ensemble, self.energies = run_mcmc(
            self.J,
            self.T,
            configuration,
            desired_samples=ensemble_size,
            autocorrelation_threshold=autocorrelation_threshold,
        )

        magnetization = []
        for configuration in self.ensemble:
            magnetization.append(measure_magnetization(configuration))
        self.magnetization = np.array(magnetization)

    def generate_rbm(self) -> None:
        if not hasattr(self, "ensemble"):
            raise ValueError("must first load or generate ensemble")

        rbm = Network(self.ensemble, BernoulliRBM)
        rbm.fit()

        self.RBM = rbm

    def generate_vae(self) -> None:
        if not hasattr(self, "ensemble"):
            raise ValueError("must first load or generate ensemble")

        vae = Network(self.ensemble, VAE)
        vae.fit()

        self.VAE = vae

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
