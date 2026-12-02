import numpy as np
import pytest
from scipy.special import ellipk  # type: ignore[import-untyped]

from spin.ensemble import (
    integrated_autocorrelation_time,
    local_energy_change,
    mc_step,
    periodic_neighbors,
)
from spin.model import Model
from spin.operators import measure_energy


@pytest.mark.parametrize("shape", [(7,), (4, 6), (5, 3)])
@pytest.mark.parametrize("J", [1.25, -0.75])
def test_local_energy_change(shape, J):
    rng = np.random.default_rng(81)
    state = rng.choice([-1, 1], size=shape)
    neighbors = periodic_neighbors(shape)
    for site in range(state.size):
        flipped = state.copy()
        flipped.flat[site] *= -1
        expected = (measure_energy(J, flipped) - measure_energy(J, state)) * state.size
        assert local_energy_change(J, state.ravel(), site, neighbors) == pytest.approx(
            expected
        )


def test_rejected_flip_keeps_state():
    state = np.ones(9)
    mc_step(1, 0.01, state, 2, periodic_neighbors((3, 3)), np.random.default_rng(17))
    np.testing.assert_array_equal(state, np.ones(9))


def test_windowed_autocorrelation_time():
    rng = np.random.default_rng(409)
    innovations = rng.normal(size=8000)
    series = np.zeros_like(innovations)
    for i in range(1, len(series)):
        series[i] = 0.7 * series[i - 1] + innovations[i]
    # For an AR(1), tau = (1 + phi) / (1 - phi).
    assert integrated_autocorrelation_time(series) == pytest.approx(1.7 / 0.3, rel=0.15)
    assert integrated_autocorrelation_time(np.ones(100)) == 1


def test_pilot_extends_to_cover_autocorrelation_time(recwarn):
    # A short minimum pilot on a fast-mixing chain grows to 50 tau without warning.
    model = Model(geometry=(4, 4), T=5.0, seed=41)
    model.generate_ensemble(5, burn_in=8, pilot_sweeps=4)
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]


def test_pilot_cap_warns_when_too_short():
    model = Model(geometry=(8, 8), T=2.27, seed=42)
    with pytest.warns(RuntimeWarning, match="thinning stride may be too small"):
        model.generate_ensemble(2, burn_in=8, pilot_sweeps=4, max_pilot_sweeps=8)


def test_seeded_chain_and_single_sample():
    first, second = (Model(geometry=(3, 5), T=3, seed=34) for _ in range(2))
    for count in (1, 10):
        for model in (first, second):
            model.generate_ensemble(count, burn_in=12, pilot_sweeps=16)
            assert model.ensemble.shape == (count, 3, 5)
            assert model.energies.shape == model.magnetization.shape == (count,)
            np.testing.assert_allclose(
                model.energies, [measure_energy(1, s) for s in model.ensemble]
            )
            np.testing.assert_array_equal(model.configuration, model.ensemble[-1])
        np.testing.assert_array_equal(first.ensemble, second.ensemble)
    assert len(np.unique(first.ensemble, axis=0)) > 1


def test_ordered_square_lattice():
    model = Model(geometry=(16, 16), T=1.5, seed=1729)
    model.generate_ensemble(400)
    # Onsager's internal energy per spin uses K(k), with scipy taking k squared.
    x = 2 / model.T
    k = 2 * np.sinh(x) / np.cosh(x) ** 2
    exact_energy = -(
        1 + 2 / np.pi * (2 * np.tanh(x) ** 2 - 1) * ellipk(k**2)
    ) / np.tanh(x)
    exact_m = (1 - np.sinh(x) ** -4) ** (1 / 8)
    m, energy = model.magnetization.mean(), model.energies.mean()
    print(
        f"ordered 2D |m| {m:.8f} (target {exact_m:.8f}), "
        f"E/N {energy:.8f} (target {exact_energy:.8f})"
    )
    assert m == pytest.approx(exact_m, abs=0.02)
    assert energy == pytest.approx(exact_energy, abs=0.03)


def test_disordered_square_lattice():
    model = Model(geometry=(16, 16), T=3.5, seed=1730)
    model.generate_ensemble(400)
    m = model.magnetization.mean()
    print(f"disordered 2D |m| {m:.8f} (target < 0.3)")
    assert m < 0.3


def test_chain_energy():
    model = Model(geometry=(64,), T=1, seed=1731)
    model.generate_ensemble(400)
    energy, target = model.energies.mean(), -np.tanh(1)
    print(f"1D E/N {energy:.8f} (target {target:.8f})")
    assert energy == pytest.approx(target, abs=0.05)


def test_chain_heat_capacity():
    # Infinite periodic chain: C/N = (J/T)^2 sech^2(J/T). At L = 64 and T = 1 the
    # correlation length is about 4 sites, so finite-size corrections are negligible.
    model = Model(geometry=(64,), T=1, seed=1731)
    model.generate_ensemble(1000)
    target = 1 / np.cosh(1) ** 2
    assert model.heat_capacity() == pytest.approx(target, rel=0.1)


def test_odd_chain_energy_uses_sequential_sweeps():
    # An odd length has no checkerboard, so this exercises the random-site sweep.
    model = Model(geometry=(63,), T=1, seed=1732)
    model.generate_ensemble(400)
    assert model.energies.mean() == pytest.approx(-np.tanh(1), abs=0.05)
