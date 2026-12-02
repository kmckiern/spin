import numpy as np
import pytest

from spin.operators import (
    adj_kernel,
    measure_energy,
    measure_heat_capacity,
    measure_magnetic_susceptibility,
    measure_magnetization,
)


def uniform_config():
    return np.ones((3, 3))


def random_config():
    return np.array(
        [[-1, 1, -1, -1], [-1, 1, -1, -1], [-1, 1, -1, -1], [-1, -1, 1, -1]]
    )


def test_adj_kernel():
    u_config = uniform_config()
    r_config = random_config()

    expected_kernel = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])

    queried_u_kernel = adj_kernel(u_config)
    assert np.all(queried_u_kernel == expected_kernel)

    queried_r_kernel = adj_kernel(r_config)
    assert np.all(queried_r_kernel == expected_kernel)


def test_measure_energy(J=1):
    u_config = uniform_config()
    r_config = random_config()

    assert measure_energy(J, np.ones(8)) == -J  # Eight aligned bonds on a ring.
    expected_u_energy = -18.0 / u_config.size
    # All 18 bonds of the 3x3 torus are aligned.
    queried_u_energy = measure_energy(J, u_config)
    assert queried_u_energy == expected_u_energy

    # The 4x4 torus has 20 aligned and 12 antiparallel bonds.
    expected_r_energy = -8.0 / r_config.size
    queried_r_energy = measure_energy(J, r_config)
    assert queried_r_energy == expected_r_energy


def test_measure_magnetization():
    u_config = uniform_config()
    r_config = random_config()

    expected_u_magnetization = 1.0
    queried_u_magnetization = measure_magnetization(u_config)
    assert queried_u_magnetization == expected_u_magnetization

    expected_r_magnetization = 0.5
    queried_r_magnetization = measure_magnetization(r_config)
    assert queried_r_magnetization == expected_r_magnetization


def test_measure_heat_capacity():
    # A constant energy series has no fluctuations.
    assert measure_heat_capacity(np.full(10, -2.0), 1, 16) == 0

    r_energies = np.array(
        [
            0.14228717,
            0.37562505,
            0.02317073,
            0.73532235,
            0.62940131,
            0.96122942,
            0.21199548,
            0.92335655,
            0.97151338,
            0.84795043,
        ]
    )
    # One spin: var(E) / T^2.
    expected = 0.11936753280322099
    assert measure_heat_capacity(r_energies, 1, 1) == pytest.approx(expected)
    # Per-spin energies from N spins: N var(E/N) / T^2.
    assert measure_heat_capacity(r_energies, 2, 16) == pytest.approx(16 * expected / 4)


def test_measure_magnetic_susceptibility():
    m = np.array([0.1, 0.3, 0.2, 0.4])
    assert measure_magnetic_susceptibility(m, 2, 16) == pytest.approx(
        16 * np.var(m) / 2
    )
