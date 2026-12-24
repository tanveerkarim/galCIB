# Perlmutter A100 GPU Speed Test — `HaloModel` (M5 Unit 1)

## Purpose
Measures `float64` GPU performance and numerical parity for the 3-bin DESI ELG × 3-band Planck HFI (`353, 545, 857 GHz`, `n_quad=512`) `HaloModel`:
1. One-time `HaloModel` cache initialization
2. Eager forward vs. JIT compile vs. Warm JIT forward (`predict_vector`)
3. `jax.value_and_grad` (exact HMC/NUTS leapfrog step cost)
4. `jax.jacfwd` (exact Fisher Jacobian)
5. `jax.vmap` batch scaling across `B = 1, 4, 8, 16, 32` (parallel HMC chains)
6. Eager-vs-JIT parity (`< 1e-10`) and finite non-zero gradient checks

## Prerequisites & Assumptions
- **CUDA-enabled JAX required:** The repository's current `.venv` has **CPU-only** `jax 0.12.1` + `jaxlib`. Before running on GPU, either point `PYTHON_BIN` at an existing CUDA-enabled JAX environment on Perlmutter, or install `jax[cuda12]` yourself in a GPU environment:
  ```bash
  export PYTHON_BIN=/path/to/your/cuda_jax_env/bin/python
  ```
- **GPU account assumption:** `run_gpu_bench.sh` assumes `--account=desi_g`. Verify your active GPU account before launching (on a Slurm-enabled login node):
  ```bash
  sacctmgr -n show associations user=$USER format=Account,Partition,QOS
  ```
  *(Note: the login node used when generating this script reported `sacctmgr: This node is not currently configured for Slurm`, so `--account=desi_g` is marked as an assumption.)*

## Filesystems & Licences
- **Reads:** `/global/homes/t/tanveerk/cib/galCIB/data/minimal/filters` (`$HOME`)
- **Writes:** `/pscratch/sd/t/tanveerk/galcib_gpu_bench/` (`$SCRATCH`)
- **Licence:** `--licenses=scratch` (no CFS access needed). If `$SCRATCH` is degraded and you want to override a held job (your action only):
  ```bash
  scontrol update job=<JOBID> Licenses=scratch:0
  ```

## Launch Commands

### Option A — Interactive GPU Allocation (recommended)
```bash
cd /global/homes/t/tanveerk/cib/galCIB
salloc --account=desi_g --constraint=gpu --qos=interactive \
  --nodes=1 --gpus-per-node=1 --cpus-per-task=32 --time=00:30:00 \
  --licenses=scratch
# Inside the allocation (set PYTHON_BIN if using a separate CUDA JAX env):
# export PYTHON_BIN=/path/to/cuda_jax_env/bin/python
exec bash jobs/gpu_bench/run_gpu_bench.sh
```
*(Pass extra flags straight through, e.g. `exec bash jobs/gpu_bench/run_gpu_bench.sh --n-repeats 50 --batch-sizes 1,4,8,16,32,64`.)*

### Option B — Debug QOS Batch Job
```bash
cd /global/homes/t/tanveerk/cib/galCIB
mkdir -p /pscratch/sd/t/tanveerk/galcib_gpu_bench/logs
sbatch jobs/gpu_bench/run_gpu_bench.sh
```

## Resource Estimate
- **Measured CPU baseline (1 login-node core):** init `11.2 s`, compile `8.6 s`, warm forward `190 ms`.
- **Estimated GPU run:** `< 3 min` wall time on 1× A100 (`< 0.05` GPU node-hours, including a `1.5×` margin above expected ~2 min; well within `00:15:00` debug / `00:30:00` interactive caps).

## Expected Outputs & Verification (Login Node)
- Output JSON: `/pscratch/sd/t/tanveerk/galcib_gpu_bench/gpu_bench_results.json`
- Logs: `/pscratch/sd/t/tanveerk/galcib_gpu_bench/logs/`
- Validate after the run finishes:
  ```bash
  .venv/bin/python jobs/gpu_bench/check_bench.py /pscratch/sd/t/tanveerk/galcib_gpu_bench
  ```
