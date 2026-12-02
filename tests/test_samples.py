from pathlib import Path

import numpy as np
import pytest

from spin.model import Model
from spin.operators import measure_energy

SAMPLES = Path(__file__).resolve().parents[1] / "samples"
SAVED = sorted(SAMPLES.rglob("*.npz"))


@pytest.mark.parametrize("filename", SAVED, ids=lambda path: path.parent.name)
def test_load_committed_sample(filename):
    model = Model.load(filename)
    assert model.ensemble.shape[1:] == model.geometry
    assert np.isin(model.ensemble, [-1, 1]).all()
    np.testing.assert_array_equal(
        model.energies, [measure_energy(model.J, s) for s in model.ensemble]
    )
    spins = model.ensemble.reshape(len(model.ensemble), -1)
    np.testing.assert_allclose(model.magnetization, abs(spins.mean(axis=1)))


def test_samples_exist():
    assert len(SAVED) == 2


@pytest.mark.parametrize("size, length", [(100, 10), (250, 40)])
def test_reference_ensemble(size, length):
    model = Model.load(SAMPLES / f"3p16_{length}x{length}_{size}" / "model.npz")
    assert model.ensemble.shape == (size, length, length)
    assert model.T == 3.16 and model.J == 1 and model.seed == 2026
    # Regenerating from the stored seed reproduces the committed ensemble.
    regenerated = Model(T=model.T, geometry=model.geometry, seed=model.seed)
    regenerated.generate_ensemble(size)
    np.testing.assert_array_equal(regenerated.ensemble, model.ensemble)
