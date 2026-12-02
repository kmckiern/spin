import warnings
from math import ceil, exp

import numpy as np

from spin.operators import measure_energy

# Sokal's rule of thumb: a run must span many autocorrelation times for the
# windowed estimate of tau to be reliable.
PILOT_TAU_MULTIPLE = 50


def periodic_neighbors(shape: tuple[int, ...]) -> np.ndarray:
    """Flat indices of the two periodic nearest neighbors along each axis."""
    if not shape or min(shape) < 3:
        raise ValueError("each lattice length must be at least 3")
    sites = np.arange(np.prod(shape)).reshape(shape)
    return np.column_stack(
        [
            np.roll(sites, shift, axis).ravel()
            for axis in range(sites.ndim)
            for shift in (-1, 1)
        ]
    )


def local_energy_change(
    J: float, spins: np.ndarray, site: int, neighbors: np.ndarray
) -> float:
    """Total change in H from flipping one site of the flattened lattice."""
    return 2 * J * float(spins[site]) * float(spins[neighbors[site]].sum())


def acceptance_criterion(delta: float, T: float, rng: np.random.Generator) -> bool:
    return delta <= 0 or (T > 0 and rng.random() < exp(-delta / T))


def mc_step(
    J: float,
    T: float,
    spins: np.ndarray,
    site: int,
    neighbors: np.ndarray,
    rng: np.random.Generator,
) -> None:
    """Attempt one Metropolis flip in place, keeping the state on rejection."""
    if acceptance_criterion(local_energy_change(J, spins, site, neighbors), T, rng):
        spins[site] *= -1


def checkerboard_masks(shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """The two sublattices whose sites share no nearest-neighbour bond.

    With periodic boundaries this needs every lattice length to be even.
    """
    if any(length % 2 for length in shape):
        raise ValueError("checkerboard updates need even lattice lengths")
    parity = np.indices(shape).sum(axis=0) % 2 == 0
    return parity, ~parity


def checkerboard_sweep(
    J: float, T: float, state: np.ndarray, rng: np.random.Generator
) -> None:
    """One Metropolis sweep in place: update each sublattice in turn.

    Sites on one sublattice have all their neighbours on the other, so their
    flips are independent given the other sublattice and can be proposed and
    accepted simultaneously. Each sweep attempts every site exactly once.
    """
    for mask in checkerboard_masks(state.shape):
        field = sum(
            np.roll(state, shift, axis).astype(np.int64)
            for axis in range(state.ndim)
            for shift in (-1, 1)
        )
        delta = 2 * J * state * field
        if T > 0:
            accept = (delta <= 0) | (
                rng.random(state.shape) < np.exp(-np.maximum(delta, 0) / T)
            )
        else:
            accept = delta <= 0
        state[mask & accept] *= -1


def integrated_autocorrelation_time(values: np.ndarray) -> float:
    """Estimate 1 + 2 sum(rho) in sweeps using Geyer's initial positive sequence."""
    centered = values - values.mean()
    covariance = np.correlate(centered, centered, mode="full")[len(values) - 1 :]
    if covariance[0] == 0:
        return 1.0
    rho = covariance / covariance[0]
    tau = -1.0
    for i in range(0, len(rho) - 1, 2):
        pair = rho[i] + rho[i + 1]
        if pair <= 0:
            break
        tau += 2 * pair
    return max(1.0, tau)


def run_mcmc(
    J: float,
    T: float,
    configuration: np.ndarray,
    desired_samples: int,
    rng: np.random.Generator,
    burn_in: int = 256,
    pilot_sweeps: int = 128,
    max_pilot_sweeps: int = 16384,
) -> tuple[np.ndarray, np.ndarray]:
    """Burn in, estimate the energy autocorrelation time, then thin by ceil(tau).

    The pilot run starts at ``pilot_sweeps`` and doubles until it spans at least
    ``PILOT_TAU_MULTIPLE`` autocorrelation times, so the estimate of tau is not
    truncated by a pilot shorter than the correlations it measures. It stops at
    ``max_pilot_sweeps`` with a warning.
    """
    if desired_samples < 1 or burn_in < 0 or pilot_sweeps < 2:
        raise ValueError(
            "need positive sample count, nonnegative burn_in and >= 2 pilot sweeps"
        )
    if max_pilot_sweeps < pilot_sweeps:
        raise ValueError("max_pilot_sweeps must be at least pilot_sweeps")
    if T < 0 or not np.isfinite(T) or not np.isfinite(J):
        raise ValueError("J and T must be finite and T must be nonnegative")
    neighbors = periodic_neighbors(configuration.shape)
    if not np.all((configuration == -1) | (configuration == 1)):
        raise ValueError("spins must be -1 or 1")
    state = np.array(configuration, dtype=np.int8, order="C", copy=True)
    spins = state.ravel()

    if all(length % 2 == 0 for length in state.shape):

        def sweep() -> None:
            checkerboard_sweep(J, T, state, rng)

    else:

        def sweep() -> None:
            for site in rng.integers(spins.size, size=spins.size).tolist():
                mc_step(J, T, spins, site, neighbors, rng)

    for _ in range(burn_in):
        sweep()
    pilot: list[float] = []
    target = pilot_sweeps
    while True:
        while len(pilot) < target:
            sweep()
            pilot.append(measure_energy(J, state))
        tau = integrated_autocorrelation_time(np.array(pilot))
        if len(pilot) >= PILOT_TAU_MULTIPLE * tau:
            break
        if len(pilot) >= max_pilot_sweeps:
            warnings.warn(
                f"pilot of {len(pilot)} sweeps is shorter than "
                f"{PILOT_TAU_MULTIPLE} x tau = {PILOT_TAU_MULTIPLE * tau:.0f}; "
                "the thinning stride may be too small",
                RuntimeWarning,
                stacklevel=2,
            )
            break
        target = min(2 * len(pilot), max_pilot_sweeps)
    stride = ceil(tau)

    ensemble = np.empty((desired_samples, *state.shape), dtype=state.dtype)
    energies = np.empty(desired_samples)
    for i in range(desired_samples):
        for _ in range(stride):
            sweep()
        ensemble[i] = state
        energies[i] = measure_energy(J, state)
    return ensemble, energies
