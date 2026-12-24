#!/bin/bash
#SBATCH --account=desi_g         # ASSUMPTION: verify GPU account via `sacctmgr`
#SBATCH --constraint=gpu
#SBATCH --qos=debug
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=32       # 32 logical CPUs per A100 GPU on Perlmutter (128 / 4)
#SBATCH --time=00:15:00
#SBATCH --licenses=scratch
#SBATCH --job-name=galcib-gpu-bench
#SBATCH --output=/pscratch/sd/t/tanveerk/galcib_gpu_bench/logs/%x-%j.out
#
# Purpose: Benchmark pure-JAX float64 HaloModel speed (forward, value_and_grad, jacfwd, vmap) on 1 A100 GPU.
# Run (either):
#   1. Interactive GPU allocation (recommended):
#        salloc --account=desi_g --constraint=gpu --qos=interactive --nodes=1 --gpus-per-node=1 --cpus-per-task=32 --time=00:30:00 --licenses=scratch
#        exec bash jobs/gpu_bench/run_gpu_bench.sh
#   2. Debug batch job:
#        mkdir -p /pscratch/sd/t/tanveerk/galcib_gpu_bench/logs
#        sbatch jobs/gpu_bench/run_gpu_bench.sh
#
# Units: 1 benchmark run (3 ELG bins x 3 Planck HFI bands x 24 ell, n_quad=512).
# Measured CPU baseline (1 core login node): init 11.2 s, compile 8.6 s, warm forward 190 ms.
# Size: 1 GPU node x 0.25 h = 0.25 node-hours wall cap (expected < 3 min / < 0.05 GPU node-hours).
# Reads: /global/homes/t/tanveerk/cib/galCIB/data/minimal/filters
# Writes: /pscratch/sd/t/tanveerk/galcib_gpu_bench/
set -uo pipefail

main() {
  REPO=/global/homes/t/tanveerk/cib/galCIB
  ROOT="${OUT_DIR:-/pscratch/sd/t/tanveerk/galcib_gpu_bench}"
  PYTHON_BIN="${PYTHON_BIN:-$REPO/.venv/bin/python}"

  cd "$REPO" || exit 5
  [ -n "${SLURM_JOB_ID:-}" ] || {
    echo "Not inside a Slurm allocation. See jobs/gpu_bench/README.md for launch commands." >&2
    exit 5
  }
  mkdir -p "$ROOT/logs"
  bash .agents/skills/perlmutter-jobs/scripts/check_inputs.sh "$REPO/data/minimal/filters" || exit 6

  [ -x "$PYTHON_BIN" ] || {
    echo "PYTHON_BIN is not executable: $PYTHON_BIN" >&2
    exit 5
  }
  export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"

  # Single-threaded CPU BLAS alongside GPU JAX (avoids thread oversubscription).
  export JAX_ENABLE_X64=True
  export XLA_PYTHON_CLIENT_PREALLOCATE=false
  export OMP_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1
  export MKL_NUM_THREADS=1
  export NUMBA_NUM_THREADS=1

  echo "Launching HaloModel GPU benchmark with PYTHON_BIN=$PYTHON_BIN -> $ROOT"
  srun --nodes=1 --ntasks=1 --gpus-per-task=1 --cpus-per-task=32 --cpu-bind=cores \
    "$PYTHON_BIN" -u "$REPO/jobs/gpu_bench/bench_halomodel_gpu.py" \
    --out "$ROOT" "$@" 2>&1 | tee -a "$ROOT/logs/run-$SLURM_JOB_ID.log"
}

main "$@"
exit $?
