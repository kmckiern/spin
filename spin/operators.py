import numpy as np


def adj_kernel(configuration: np.ndarray) -> np.ndarray:
    """Nearest-neighbor stencil with two neighbors along each axis."""
    if not configuration.ndim or min(configuration.shape) < 3:
        raise ValueError("each lattice length must be at least 3")
    kernel = np.zeros((3,) * configuration.ndim, dtype=int)
    for axis in range(kernel.ndim):
        site = [1] * kernel.ndim
        for offset in (0, 2):
            site[axis] = offset
            kernel[tuple(site)] = 1
    return kernel


def measure_energy(J: float, configuration: np.ndarray) -> float:
    """Periodic nearest-neighbor Hamiltonian per spin, counting each bond once."""
    if not configuration.ndim or min(configuration.shape) < 3:
        raise ValueError("each lattice length must be at least 3")
    bonds = sum(
        (configuration * np.roll(configuration, -1, axis)).sum()
        for axis in range(configuration.ndim)
    )
    return float(-J * bonds / configuration.size)


def measure_magnetization(configuration: np.ndarray) -> float:
    """Absolute magnetization per spin."""
    return float(abs(configuration.mean()))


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
