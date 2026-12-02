import numpy as np
import pytest
import torch

from spin.model import Model
from spin.networks.gan import GAN
from spin.networks.rbm import RBM
from spin.networks.vae import VAE


@pytest.fixture(scope="module")
def ensemble():
    model = Model(geometry=(4, 4), T=1.8, seed=33)
    model.generate_ensemble(100)
    return model.ensemble


@pytest.mark.parametrize(
    "estimator, rate, score",
    [
        (RBM, 0.03, "score_samples"),
        (VAE, 0.03, "score_samples"),
        (GAN, 0.001, "critic_values"),
    ],
)
def test_seeded_training(ensemble, estimator, rate, score):
    options = dict(n_components=4, batch_size=16, learning_rate=rate, seed=8)
    baseline = estimator(n_iter=0, **options).fit(ensemble)
    global_state = torch.get_rng_state().clone()
    first, second = (estimator(n_iter=20, **options).fit(ensemble) for _ in range(2))
    scores = getattr(first, score)(ensemble)
    assert scores.shape == (len(ensemble),)
    assert scores.mean() > getattr(baseline, score)(ensemble).mean()
    assert first.train_loss[-1] < first.train_loss[0]
    assert len(first.train_loss) == 20
    np.testing.assert_array_equal(first.train_loss, second.train_loss)
    np.testing.assert_array_equal(scores, getattr(second, score)(ensemble))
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


def test_generate_passes_options_and_uses_whole_ensemble(ensemble):
    model = Model(seed=7)
    model.ensemble = ensemble
    model.generate_rbm(n_components=3, n_iter=2, k=2)
    assert model.RBM is not None
    assert model.RBM.weight.shape == (3, 16)
    assert model.RBM.k == 2
    assert len(model.RBM.train_loss) == 2


def test_networks_refit_identically_after_reload(ensemble, tmp_path):
    model = Model(seed=39, save_path=tmp_path)
    model.ensemble = ensemble
    model.magnetization = abs(ensemble.reshape(len(ensemble), -1).mean(axis=1))
    model.energies = np.zeros(len(ensemble))
    model.generate_rbm()
    model.generate_vae()
    model.generate_gan()
    loaded = Model.load(model.save())
    assert loaded.RBM is loaded.VAE is loaded.GAN is None
    loaded.generate_rbm()
    loaded.generate_vae()
    loaded.generate_gan()
    for original, refit in (
        (model.RBM, loaded.RBM),
        (model.VAE, loaded.VAE),
        (model.GAN, loaded.GAN),
    ):
        assert original is not None and refit is not None
        np.testing.assert_array_equal(original.sample(4), refit.sample(4))


def test_gradient_penalty_uses_per_sample_norm():
    gan = GAN(seed=40)
    layer = torch.nn.Linear(4, 1, bias=False)
    gan.critic = torch.nn.Sequential(layer)
    real = torch.ones(3, 4)
    for weight, expected in ((1.0, 1.0), (0.5, 0.0)):
        with torch.no_grad():
            layer.weight.fill_(weight)
        # In four dimensions, the gradient of this linear critic has norm 2w.
        assert gan._gradient_penalty(real, -real).item() == pytest.approx(expected)
