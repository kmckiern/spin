from pathlib import Path

import numpy as np
import pytest

from spin.model import Model
from spin.operators import measure_energy

SAMPLES = Path(__file__).resolve().parents[1] / "samples"
PICKLES = sorted(SAMPLES.rglob("*.pkl"))


@pytest.mark.parametrize("filename", PICKLES, ids=lambda path: path.parent.name)
def test_load_committed_sample(filename):
    model = Model(model_file=filename)
    assert model.ensemble.shape[1:] == model.geometry
    assert np.isin(model.ensemble, [-1, 1]).all()
    np.testing.assert_array_equal(
        model.energies, [measure_energy(model.J, s) for s in model.ensemble]
    )
    spins = model.ensemble.reshape(len(model.ensemble), -1)
    np.testing.assert_allclose(model.magnetization, abs(spins.mean(axis=1)))


@pytest.mark.parametrize(
    "size, length, name", [(100, 10, "model.pkl"), (250, 40, "model_0.pkl")]
)
def test_reference_ensemble(size, length, name):
    model = Model(model_file=SAMPLES / f"3p16_{length}x{length}_{size}" / name)
    assert model.ensemble.shape == (size, length, length)
    assert model.T == 3.16 and model.J == 1 and model.seed == 2026
    if length == 10:
        assert model.RBM is not None
        assert model.RBM.model.sample(3).shape == (3, length**2)
