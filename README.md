# spin

Generate periodic Ising configurations in one or two dimensions, measure their energy and magnetization, and fit a PyTorch RBM, variational autoencoder, or Wasserstein GAN with gradient penalty.

## Install and run

From a checkout with Python 3.12, install the package and its dependencies with `python -m pip install -e .`.

```python
from spin.model import Model

model = Model(J=1, T=1.5, geometry=(16, 16), seed=2026)
model.generate_ensemble(100)
print(model.energies.mean(), model.magnetization.mean())

model.generate_rbm()
samples = model.RBM.model.sample(10, n_gibbs=20).reshape(10, 16, 16)
```

`generate_vae()` and `generate_gan()` fit the other networks. Each estimator scores individual configurations and samples flattened arrays of spins in {-1, +1}. The network wrapper selects the highest mean validation score on a seeded 60/20/20 training, validation and test split.

## Hamiltonian and sampling

The Hamiltonian is $H = -J \sum_{\langle i,j\rangle} s_i s_j$, with periodic boundaries, each nearest-neighbor bond counted once, and $k_B = 1$. An all-up square lattice has energy per spin $-2J$. An all-up chain has energy per spin $-J$. The ensemble stores $H/N$ in `energies` and $|\sum_i s_i|/N$ in `magnetization`.

On a lattice with $N$ spins, each Metropolis sweep attempts $N$ flips, drawing sites uniformly with replacement. By default, `generate_ensemble` discards 256 burn-in sweeps and then runs a pilot of at least 128 sweeps to estimate the integrated autocorrelation time τ of the energy. The pilot doubles until it spans at least 50τ, up to `max_pilot_sweeps` (16384 by default, with a warning if reached), so τ is not underestimated near the critical point. The spacing between samples is τ rounded up. Set `burn_in`, `pilot_sweeps` and `max_pilot_sweeps` in sweeps to adjust these runs.

## Samples and tests

Both committed ensembles use $J=1$, $T=3.16$ and seed **2026**. The 10×10 sample contains 100 configurations, a fitted RBM and two plots. The 40×40 sample contains 250 configurations. Run `python examples/load.py` to load the smaller one.

To run the tests, install the test dependencies with `python -m pip install pytest scipy`, then run `MPLBACKEND=Agg python -m pytest -q` from the repository root.
