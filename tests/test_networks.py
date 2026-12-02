import numpy as np
import pytest
import torch

from spin.model import Model
from spin.networks.network import Network
from spin.networks.rbm import RBM
from spin.networks.vae import VAE


@pytest.fixture(scope="module")
def ensemble():
    model = Model(geometry=(4, 4), T=1.8, seed=33)
    model.generate_ensemble(100)
    return model.ensemble


@pytest.mark.parametrize("estimator", [RBM, VAE])
def test_seeded_training(ensemble, estimator):
    options = dict(n_components=4, batch_size=16, learning_rate=0.03, seed=8)
    baseline = estimator(n_iter=0, **options).fit(ensemble)
    global_state = torch.get_rng_state().clone()
    first, second = (estimator(n_iter=20, **options).fit(ensemble) for _ in range(2))
    scores = first.score_samples(ensemble)
    assert scores.shape == (len(ensemble),)
    assert scores.mean() > baseline.score_samples(ensemble).mean()
    assert first.train_loss[-1] < first.train_loss[0]
    assert len(first.train_loss) == 20
    np.testing.assert_array_equal(first.train_loss, second.train_loss)
    np.testing.assert_array_equal(scores, second.score_samples(ensemble))
    samples = first.sample(12)
    assert samples.shape == (12, 16)
    assert np.isin(samples, [-1, 1]).all()
    np.testing.assert_array_equal(samples, second.sample(12))
    assert torch.equal(global_state, torch.get_rng_state())


def test_rbm_gibbs_steps(ensemble):
    first, second = (RBM(k=3, seed=12, n_iter=2).fit(ensemble) for _ in range(2))
    np.testing.assert_array_equal(
        first.sample(10, n_gibbs=4), second.sample(10, n_gibbs=4)
    )


def test_network_split_and_selection(ensemble):
    rates = [0.001, 0.08]
    search = Network(ensemble, RBM, learning_rate=rates, n_epochs=[5], seed=12)
    search.fit()
    assert search.train.shape == (60, 16)
    assert search.test.shape == search.valid.shape == (20, 16)
    scores = []
    for rate in rates:
        candidate = Network(ensemble, RBM, learning_rate=[rate], n_epochs=[5], seed=12)
        np.testing.assert_array_equal(candidate.train, search.train)
        candidate.fit()
        scores.append(candidate.scores["valid"])
    assert scores[0] != scores[1]
    assert search.scores["valid"] == max(scores)


def test_model_networks_survive_reload(ensemble, tmp_path):
    model = Model(seed=39, save_path=tmp_path)
    model.ensemble = ensemble
    model.generate_rbm()
    model.generate_vae()
    model.save_model()
    loaded = Model(model_file=tmp_path / "model.pkl")
    for original, restored in ((model.RBM, loaded.RBM), (model.VAE, loaded.VAE)):
        assert original is not None and restored is not None
        np.testing.assert_array_equal(
            original.model.sample(4), restored.model.sample(4)
        )
