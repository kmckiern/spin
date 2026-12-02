from pathlib import Path

import numpy as np
from sklearn.neural_network import BernoulliRBM

from spin.model import Model
from spin.networks.network import Network

RESOURCES = Path(__file__).parent / "resources"


def test_rbm_init():
    ensemble = np.load(RESOURCES / "high_T_4x4_ensemble_5000.npy")
    rbm = Network(ensemble, BernoulliRBM)

    assert rbm.train.shape == (3000, 16)
    assert rbm.test.shape == (1000, 16)
    assert rbm.valid.shape == (1000, 16)

    chain = Network(ensemble[:, 0, :], BernoulliRBM)
    assert chain.n_visible == 4
    assert chain.n_hidden == 2


def test_rbm_fit():
    ensemble = np.load(RESOURCES / "high_T_4x4_ensemble_5000.npy")
    rbm = Network(ensemble, BernoulliRBM)
    rbm.fit()

    assert hasattr(rbm, "scores")
    assert hasattr(rbm, "model")


def test_rbm_from_model():
    model = Model(geometry=(4, 4), T=3)
    model.random_configuration()
    model.generate_ensemble(50, autocorrelation_threshold=0.5)

    model.generate_rbm()

    rbm = model.RBM

    assert hasattr(rbm, "scores")
    assert hasattr(rbm, "model")
