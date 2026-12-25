# Perlmutter A100 GPU & HMC Guide

`galCIB` is written as pure, vectorized, `float64` JAX tensor contractions so identical model code runs on CPU laptops and NVIDIA A100 GPUs. See also [Tutorial 04 (`04_autodiff_fisher_and_hmc.ipynb`)](tutorials/04_autodiff_fisher_and_hmc.ipynb) and [Tutorial 05 (`05_jit_vmap_and_gpu.ipynb`)](tutorials/05_jit_vmap_and_gpu.ipynb).

---

## 1. Benchmark Suite (`jobs/gpu_bench/`)

The repository includes a ready-to-launch `float64` GPU benchmark in `jobs/gpu_bench/` (see `jobs/gpu_bench/README.md`) profiling a 3-bin DESI ELG × 3-band Planck HFI (`353, 545, 857 GHz`, `n_quad=512`) `HaloModel`:

1. One-time `HaloModel` cache initialization
2. Eager forward vs. JIT compile vs. warm JIT forward (`predict_vector`)
3. `jax.value_and_grad` (exact HMC/NUTS leapfrog step cost)
4. `jax.jacfwd` (exact Fisher Jacobian)
5. `jax.vmap` batch scaling across `B = 1, 4, 8, 16, 32` (parallel HMC chains)
6. Eager-vs-JIT numerical parity (`< 1e-10`) and finite gradient checks

### Recorded Single-Core CPU Reference Baseline

Measured on 1 login-node CPU core (`jobs/gpu_bench/README.md`):

| Stage | Time |
|---|---:|
| One-time `HaloModel` cache init | `11.2 s` |
| JIT compile (`predict_vector`) | `8.6 s` |
| Warm JIT forward | `190 ms` |

### Launching on Perlmutter (1× A100)

Install CUDA-enabled JAX (`uv sync --extra cuda12` or point `PYTHON_BIN` at a CUDA JAX environment), verify your active GPU account with `sacctmgr`, and run inside a GPU allocation or debug batch job:

```bash
cd <galCIB-repo>
# Option A: interactive GPU allocation
salloc --account=<your_gpu_account> --constraint=gpu --qos=interactive \
  --nodes=1 --gpus-per-node=1 --cpus-per-task=32 --time=00:30:00 \
  --licenses=scratch
exec bash jobs/gpu_bench/run_gpu_bench.sh

# Option B: debug batch job
mkdir -p "$SCRATCH/galcib_gpu_bench/logs"
sbatch jobs/gpu_bench/run_gpu_bench.sh
```

Validate output JSON and logs afterwards on a login node:

```bash
.venv/bin/python jobs/gpu_bench/check_bench.py "$SCRATCH/galcib_gpu_bench"
```

---

## 2. Parallel Chain Batching with `jax.vmap`

Keep `HaloModel` and all static configuration outside the traced function, and map purely over unconstrained parameter arrays:

```python
import jax
import jax.numpy as jnp

from galCIB import gaussian_loglike

def log_prob(theta):
    pred = model.predict_vector(theta)
    return gaussian_loglike(pred, data_vec, chol_cov)

batched_val_and_grad = jax.jit(jax.vmap(jax.value_and_grad(log_prob)))
# thetas has shape (n_chains, n_params)
lp, grads = batched_val_and_grad(thetas)
```

---

## 3. BlackJAX & NumPyro Integration

`galCIB.inference` is **sampler-agnostic**: it provides stateless `project_bandpowers`, `prepare_covariance`, `gaussian_loglike`, and exact `fisher_from_model` primitives that plug directly into unconstrained smooth prior bijections (e.g., logit/exp transforms mapping `ParamSpec.bounds` to $\mathbb{R}^D$).

### BlackJAX (`blackjax.nuts`)

```python
import blackjax
import jax

def logdensity_fn(u):
    theta = to_params(u)           # smooth bijection from R^D -> prior box
    return log_prob(theta) + log_abs_det_jacobian(u)

nuts = blackjax.nuts(logdensity_fn, step_size=0.05, inverse_mass_matrix=inv_mass)
state = nuts.init(u0)
step = jax.jit(nuts.step)
```

### NumPyro (`numpyro.infer.NUTS`)

```python
import jax
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS

def numpyro_model(y, prior_scales: dict[str, float]):
    # Supply prior_scales matching native shot-noise units (sr, Jy, Jy^2/sr)
    # for unbounded parameters (bounds=None).
    theta = {
        p.name: numpyro.sample(
            p.name,
            dist.Uniform(*p.bounds)
            if p.bounds is not None
            else dist.Normal(p.default, prior_scales[p.name]),
        )
        for p in model.spec.params
        if not p.fixed
    }
    mu = model.predict_vector(theta)
    numpyro.factor("likelihood", gaussian_loglike(mu, y, chol_cov))

mcmc = MCMC(NUTS(numpyro_model), num_warmup=200, num_samples=500)
mcmc.run(jax.random.PRNGKey(0), y=data_vec, prior_scales=shot_noise_scales)
```

See [Tutorial 04](tutorials/04_autodiff_fisher_and_hmc.ipynb) for a complete runnable pure-JAX leapfrog HMC demonstration with preconditioned Fisher mass matrix.
