from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import torch


def spin_tensor(data: np.ndarray) -> torch.Tensor:
    """Flatten lattice axes and check the shared spin representation."""
    if data.ndim < 2 or data.size == 0:
        raise ValueError("expected a nonempty batch of spin configurations")
    if not np.all((data == -1) | (data == 1)):
        raise ValueError("spins must be -1 or 1")
    return torch.as_tensor(data.reshape(len(data), -1), dtype=torch.float32)


def spin_array(bits: torch.Tensor) -> np.ndarray:
    return (2 * bits - 1).to(torch.int8).numpy()


def torch_generator(seed: int | None) -> torch.Generator:
    rng = torch.Generator()
    if seed is None:
        rng.seed()
    else:
        rng.manual_seed(seed)
    return rng


@contextmanager
def seeded_layers(rng: torch.Generator) -> Iterator[None]:
    """Initialize standard CPU layers from the model RNG and restore global state."""
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(rng.get_state())
        yield
        rng.set_state(torch.get_rng_state())
