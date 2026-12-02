import copy
from collections.abc import Sequence
from typing import Literal, cast, overload

import numpy as np

from spin.operators import measure_energy


def flip_spin(configuration: np.ndarray, seed: int | None = None) -> np.ndarray:
    """Flip random spin on lattice"""

    if seed is not None:
        np.random.seed(seed)

    # identify random index
    flip_indices = []
    for dimension in configuration.shape:
        if isinstance(dimension, int):
            index = np.random.randint(dimension)
            flip_indices.append(index)

    configuration = copy.copy(configuration)
    configuration[tuple(flip_indices)] *= -1
    return configuration


def acceptance_criterion(
    energy_i: float, energy_f: float, T: float, seed: int | None = None
) -> bool:
    """Gibbs acceptance"""

    if seed is not None:
        np.random.seed(seed)

    energy_difference = 2 * (energy_f - energy_i)
    gibbs_criterion = np.exp(-1.0 * energy_difference / T)
    if (energy_difference < 0) or (np.random.rand() < gibbs_criterion):
        return True
    return False


def mc_step(
    J: float, T: float, configuration: np.ndarray, seed: int | None = None
) -> tuple[np.ndarray, float] | None:
    """To take a step, flip a spin and check for acceptance"""

    if seed is not None:
        np.random.seed(seed)

    energy = measure_energy(J, configuration)

    while True:
        # flip spin
        configuration_n = flip_spin(configuration, seed)
        energy_n = measure_energy(J, configuration_n)

        # accept according to acceptance criterion
        if acceptance_criterion(energy, energy_n, T, seed):
            return configuration_n, energy_n
        if seed is not None:
            return None


def check_convergence(
    energies: Sequence[float] | np.ndarray, threshold: float = 0.4
) -> bool:
    """Converged if standard error of the energy < threshold"""

    ste = np.std(energies) / (len(energies) ** 0.5)
    if ste < threshold:
        return True
    return False


def check_autocorrelation(
    configurations: list[np.ndarray] | tuple[np.ndarray, ...] | np.ndarray,
    energies: Sequence[float] | np.ndarray,
    desired_samples: int,
    threshold: float = 0.05,
    min_lag: int = 10,
) -> np.intp | float:
    """Determine autocorrelation of time series"""

    # NumPy also coerces a sequence on the left of a scalar subtraction.
    energies = energies - np.mean(energies)  # type: ignore[operator]
    n_samples = len(energies)
    for lag in np.arange(min_lag, n_samples, 2):
        ac = np.corrcoef(energies[: n_samples - lag], energies[lag:n_samples])[0, 1]
        if np.abs(ac) < threshold:
            uncorrelated = configurations[::lag]
            if len(uncorrelated) >= desired_samples:
                return lag
            else:
                return np.inf
    return np.inf


@overload
def run_mcmc(
    J: float,
    T: float,
    configuration: np.ndarray,
    desired_samples: Literal[1] = 1,
    min_step_multiplier: float = 1,
    autocorrelation_threshold: float = 0.7,
    seed: int | None = None,
) -> np.ndarray: ...


@overload
def run_mcmc(
    J: float,
    T: float,
    configuration: np.ndarray,
    desired_samples: int,
    min_step_multiplier: float = 1,
    autocorrelation_threshold: float = 0.7,
    seed: int | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]: ...


def run_mcmc(
    J: float,
    T: float,
    configuration: np.ndarray,
    desired_samples: int = 1,
    min_step_multiplier: float = 1,
    autocorrelation_threshold: float = 0.7,
    seed: int | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Generate samples until either:
    - convergence criterion is met (chain is `mixed`)
    - desired number of independent samples found
    """
    min_steps = configuration.size * min_step_multiplier
    if seed is not None:
        np.random.seed(seed)

    configurations = []
    energies = []

    while True:
        # A rejected seeded step keeps the original unpacking error.
        configuration, energy = mc_step(J, T, configuration, seed)  # type: ignore[misc]
        configurations.append(configuration)
        energies.append(energy)

        if len(energies) > min_steps:
            if desired_samples == 1:
                if check_convergence(energies):
                    return configurations[-1]
            else:
                lag = check_autocorrelation(
                    configurations,
                    energies,
                    desired_samples,
                    threshold=autocorrelation_threshold,
                )

                if lag < np.inf:
                    stride = cast(np.intp, lag)
                    ensemble = np.array(configurations)[::stride][:desired_samples]
                    sampled_energies = np.array(energies)[::stride][:desired_samples]
                    return ensemble, sampled_energies

            min_steps *= 2
