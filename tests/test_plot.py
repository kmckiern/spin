import matplotlib.pyplot as plt
import numpy as np
import pytest

from spin.model import Model
from spin.plot import plot_ensemble, plot_rbm, plot_train


@pytest.mark.parametrize("geometry", [(8,), (4, 6)])
def test_plot_ensemble(geometry, tmp_path):
    model = Model(T=2.5, geometry=geometry, seed=118, save_path=tmp_path)
    model.generate_ensemble(25)
    plot_ensemble(model)
    assert plt.imread(tmp_path / "ensemble.png").std() > 0


def test_plot_fitted_networks(tmp_path):
    model = Model(T=2.5, geometry=(4, 4), seed=17, save_path=tmp_path)
    model.generate_ensemble(25)
    model.generate_rbm()
    model.generate_vae()
    model.generate_gan()
    plot_rbm(model)
    for name in ("RBM", "VAE", "GAN"):
        plot_train(model, name)
        assert (tmp_path / f"{name}_opt.png").stat().st_size > 0
    assert np.ptp(plt.imread(tmp_path / "rbm.png")) > 0
