from typing import cast

import numpy as np
from scipy.ndimage import convolve  # type: ignore[import-untyped]


def adj_kernel(configuration: np.ndarray) -> np.ndarray:
    """Creates adjacency kernel for arbitrary dimensional array"""
    # ensure each dimension is gt 2
    for dim_length in configuration.shape:
        assert dim_length > 2

    # create kernel of correct shape
    kernel = np.ones(configuration.shape)
    kernel = kernel[tuple(slice(0, 3) for i in kernel.shape)]

    # zero non adjacent / center
    if kernel.ndim > 1:
        non_adj = kernel[tuple(slice(None, None, j - 1) for j in kernel.shape)]
        non_adj *= 0
    center = kernel[tuple(slice(j - 2, j - 1, j) for j in kernel.shape)]
    center *= 0
    return kernel


def measure_energy(J: float, configuration: np.ndarray) -> float:
    """Evaluate hamiltonian via normalized convolution with kernel"""
    kernel = adj_kernel(configuration)
    c = convolve(configuration, kernel, mode="wrap")
    energy = -1.0 * J * np.sum(c * configuration) / np.sum(kernel)
    return energy / configuration.size


def measure_magnetization(configuration: np.ndarray) -> float:
    """Given by normalized sum over all spin values"""
    for d in range(configuration.ndim):
        if d == 0:
            mag = configuration.sum(-1)
        else:
            mag = mag.sum(-1)
    mag = np.abs(mag)

    # All lattice axes have been summed, leaving a scalar.
    return cast(float, mag / configuration.size)


def measure_heat_capacity(
    energy: float | np.ndarray, temperature: float, n_spin: int = 1
) -> float:
    return (np.mean(energy**2) - np.mean(energy) ** 2) / (temperature**2 * n_spin)


def measure_magnetic_susceptibility(
    magnetization: float | np.ndarray, temperature: float, n_spin: int = 1
) -> float:
    return (np.mean(magnetization**2) - np.mean(magnetization) ** 2) / (
        temperature * n_spin
    )
