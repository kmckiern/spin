# spin

Simulate periodic Ising spin lattices with Metropolis Monte Carlo, measure thermodynamic observables, and fit PyTorch generative models to the resulting ensembles.

## Quick start

Requires Python 3.12 or newer. Install the package from a checkout with `python -m pip install -e .`.

```python
from spin.model import Model

model = Model(J=1, T=1.5, geometry=(16, 16), seed=2026)
model.generate_ensemble(100)
print(model.energies.mean(), model.magnetization.mean())

model.generate_rbm()
samples = model.RBM.sample(10, n_gibbs=20).reshape(10, 16, 16)
```

## Model and sampling

Spins $s_i \in \{-1, +1\}$ sit on a periodic lattice with nearest-neighbor Hamiltonian $H = -J \sum_{\langle i,j\rangle} s_i s_j$, counting each bond once with $k_B = 1$. An all-up configuration therefore has energy per spin $-J$ on a 1D chain and $-2J$ on a 2D square lattice. Generating an ensemble records per-spin energy $H/N$ in `energies` and absolute magnetization $|\sum_i s_i|/N$ in `magnetization`; `heat_capacity()` and `magnetic_susceptibility()` estimate the corresponding response functions from their fluctuations.

On lattices with even side lengths, each Metropolis sweep updates the two non-interacting checkerboard sublattices in turn, attempting every site once. On odd-length lattices, a sweep attempts $N$ single-site flips at sites drawn uniformly with replacement.

To avoid correlated draws, `generate_ensemble` discards an initial burn-in and then runs an adaptive pilot to estimate the energy's integrated autocorrelation time $\tau$. The pilot doubles until it spans at least $50\tau$ (up to `max_pilot_sweeps`), so $\tau$ is not underestimated near the critical point, and saved configurations are spaced by $\lceil\tau\rceil$ sweeps. The `burn_in`, `pilot_sweeps`, and `max_pilot_sweeps` arguments adjust these runs.

## Generative models

`generate_rbm()`, `generate_vae()`, and `generate_gan()` each fit a PyTorch model to the full ensemble and attach it to `model.RBM`, `model.VAE`, or `model.GAN`. Keyword arguments pass through to the network constructor, for example `model.generate_rbm(n_components=64, n_iter=200, k=5)`.

- **RBM**: Bernoulli restricted Boltzmann machine trained with $k$-step contrastive divergence.
- **VAE**: Variational autoencoder with a diagonal Gaussian latent space and Bernoulli decoder.
- **GAN**: Wasserstein GAN with gradient penalty on interpolated configurations.

Every fitted network exposes `sample(n)`, which returns flattened spin arrays in $\{-1, +1\}$, and `train_loss`, recorded once per epoch. For evaluating held-out configurations, the RBM and VAE provide `score_samples(data)` (log pseudo-likelihood and ELBO, respectively), whereas the GAN provides `critic_values(data)`, whose scale is specific to each fit.

## Saving and testing

`model.save()` writes parameters and the ensemble to a NumPy `.npz` archive (defaulting to `save_path/model.npz`), and `Model.load(path)` reads it back. Fitted networks are not saved; refitting them with the same seed reproduces them.

To run the test suite, install the test extras with `python -m pip install -e ".[test]"` and run `MPLBACKEND=Agg python -m pytest -q`.
