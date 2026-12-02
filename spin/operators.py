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
    energy_per_spin: np.ndarray, temperature: float, n_spin: int
) -> float:
    """Heat capacity per spin, var(E) / (N T^2) = N var(E/N) / T^2."""
    return n_spin * float(np.var(energy_per_spin)) / temperature**2


def measure_magnetic_susceptibility(
    magnetization_per_spin: np.ndarray, temperature: float, n_spin: int
) -> float:
    """Susceptibility per spin from |M|/N, N var(|M|/N) / T."""
    return n_spin * float(np.var(magnetization_per_spin)) / temperature
