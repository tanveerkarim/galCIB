"""Perlmutter A100 GPU speed & numerical parity benchmark for ``galCIB.HaloModel``.

Benchmarks the canonical 3-bin DESI ELG x 3-band Planck HFI (353, 545, 857 GHz,
``n_quad=512``, ``color_correction="planck"``, ``cib_sfr="M21"``,
``cib_sed="Y23"``, ``cib_ncen_ir="Zheng05"``, Astropy ``Planck18``) model in
``float64`` precision:

1. One-time ``HaloModel`` cache initialization
2. Eager forward ``predict_vector(theta)``
3. JIT compile + Warm JIT forward ``predict_vector(theta)``
4. JIT compile + Warm JIT ``jax.value_and_grad`` (HMC/NUTS leapfrog step cost)
5. JIT compile + Warm JIT ``jax.jacfwd`` (exact Fisher Jacobian)
6. JIT compile + Warm JIT ``jax.vmap(predict_vector)`` across batch sizes
   (parallel HMC chains)
7. Eager vs. JIT parity check + finite-gradient check

Results and full provenance are written atomically to
``<out>/gpu_bench_results.json``.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from typing import Any
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from galCIB import Cosmology, GalaxySurvey, HaloModel, enable_x64
from galCIB.physics.cib.sed import load_planck_bandpasses
from galCIB.powerspectra.pk3d import DEFAULT_HMALPHA

enable_x64()


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _git_provenance(repo_root: Path) -> dict[str, Any]:
    info: dict[str, Any] = {"commit": "unknown", "dirty": None}
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, text=True, timeout=5
        ).strip()
        dirty_out = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=repo_root, text=True, timeout=5
        )
        info["commit"] = commit
        info["dirty"] = bool(dirty_out.strip())
    except Exception:
        pass
    return info


def _sha256_dir(directory: Path) -> dict[str, str]:
    digests: dict[str, str] = {}
    if not directory.is_dir():
        return digests
    for p in sorted(directory.iterdir()):
        if p.is_file():
            h = hashlib.sha256()
            with p.open("rb") as fh:
                for chunk in iter(lambda: fh.read(65536), b""):
                    h.update(chunk)
            digests[p.name] = h.hexdigest()
    return digests


def _device_info() -> dict[str, Any]:
    devs = jax.devices()
    return {
        "default_backend": str(jax.default_backend()),
        "device_count": len(devs),
        "devices": [
            {
                "id": int(d.id),
                "platform": str(d.platform),
                "device_kind": str(getattr(d, "device_kind", "unknown")),
            }
            for d in devs
        ],
    }


def _gpu_memory_stats() -> dict[str, Any] | None:
    try:
        dev = jax.devices()[0]
        if str(dev.platform) == "cpu":
            return None
        stats = dev.memory_stats()
        if stats is None:
            return None
        return {k: int(v) for k, v in stats.items() if isinstance(v, (int, np.integer))}
    except Exception:
        return None


def _time_stats(times_s: list[float]) -> dict[str, float]:
    arr = np.asarray(times_s, dtype=np.float64) * 1e3  # ms
    return {
        "mean_ms": float(np.mean(arr)),
        "median_ms": float(np.median(arr)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
        "std_ms": float(np.std(arr)),
        "n_repeats": int(arr.size),
    }


def _make_gaussian_dndz(z: np.ndarray, mu: float, sigma: float, ntot: float) -> np.ndarray:
    prof = np.exp(-0.5 * ((z - mu) / sigma) ** 2)
    return (prof / np.trapezoid(prof, z)) * ntot


def _build_benchmark_model(
    repo_root: Path,
    *,
    n_ell: int,
    quick: bool,
) -> tuple[HaloModel, dict[str, float], list[str], float]:
    if quick:
        z = np.linspace(0.05, 4.0, 21)
        k = np.logspace(-3.5, 1.5, 60)
        Mh = np.logspace(8.0, 15.0, 71)
        n_quad = 64
        ell = np.geomspace(50.0, 2000.0, min(n_ell, 12))
    else:
        z = np.linspace(0.05, 4.0, 41)
        k = np.logspace(-3.5, 1.5, 120)
        Mh = np.logspace(8.0, 15.0, 141)
        n_quad = 512
        ell = np.geomspace(50.0, 2000.0, n_ell)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, message=r"Massive neutrinos active")
        cosmo = Cosmology(z, k, Mh, use_little_h=False)
    grid = cosmo.to_jax_grid()

    bp = load_planck_bandpasses(
        repo_root / "data" / "minimal" / "filters",
        nu_obs=(353.0, 545.0, 857.0),
        n_quad=n_quad,
    )

    bin_specs = [
        ("elg0", 0.90, 0.08, 1200.0, 1.85),
        ("elg1", 1.15, 0.09, 1500.0, 2.05),
        ("elg2", 1.40, 0.10, 1100.0, 2.25),
    ]
    surveys = {
        name: GalaxySurvey.from_grid(
            grid,
            dndz_per_deg2=_make_gaussian_dndz(z, mu, sig, ntot),
            mag_alpha=alpha,
            name=name,
        )
        for name, mu, sig, ntot, alpha in bin_specs
    }

    t0 = time.perf_counter()
    model = HaloModel(
        grid,
        ell,
        galaxy_surveys=surveys,
        cib_sed_provider=bp,
        hod="DESI-ELG",
        gal_profile="mixed",
        cib_sfr="M21",
        cib_sed="Y23",
        cib_ncen_ir="Zheng05",
        cib_profile="nfw",
        color_correction="planck",
        color_correct_shot_noise=True,
        cib_units="Jy/sr",
        matter_model="halofit",
        hmalpha=DEFAULT_HMALPHA,
        one_halo_damping=True,
        include_cross_cen_cen=False,
        limber_offset=0.5,
        interp_mode="log_log",
        oob_policy="zero",
        free_params=["elg1.mag_alpha", "hmalpha"],
    )
    t_init_s = time.perf_counter() - t0

    params = model.defaults()
    params["elg0.sn_gg"] = 1.5e-7
    params["elg1.sn_gg"] = 1.2e-7
    params["elg2.sn_gg"] = 1.8e-7
    params["elg1.sn_gI_353"] = 0.05
    params["cib.sn_II_353x353"] = 220.0
    params["cib.sn_II_545x545"] = 1800.0
    params["cib.sn_II_857x857"] = 6000.0

    diff_names = [
        "elg1.log10Mc",
        "elg1.As",
        "elg1.mag_alpha",
        "cib.log10Mpeak",
        "cib.log10L0",
        "cib.beta_dust",
        "cib.T0",
        "hmalpha",
    ]
    return model, params, diff_names, t_init_s


def main() -> int:
    parser = argparse.ArgumentParser(description="Perlmutter GPU benchmark for galCIB HaloModel.")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for JSON results.")
    parser.add_argument("--n-repeats", type=int, default=20, help="Warm-JIT repeat count.")
    parser.add_argument(
        "--batch-sizes",
        type=str,
        default="1,4,8,16,32",
        help="Comma-separated vmap batch sizes (simulating parallel HMC chains).",
    )
    parser.add_argument("--n-ell", type=int, default=24, help="Number of multipoles.")
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Allow running on CPU (for login-node smoke checks).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use reduced grid size for fast CPU smoke testing.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    args.out.mkdir(parents=True, exist_ok=True)
    dev_info = _device_info()
    print(f"JAX backend: {dev_info['default_backend']} | devices: {dev_info['devices']}")

    if dev_info["default_backend"] == "cpu" and not args.allow_cpu:
        print(
            "ERROR: Only CPU JAX devices were found, and --allow-cpu was not set.\n"
            "Install CUDA JAX in your GPU environment (e.g. `jax[cuda12]`) or pass\n"
            "PYTHON_BIN=/path/to/cuda_jax_env/bin/python to run_gpu_bench.sh.",
            file=sys.stderr,
        )
        return 2

    batch_sizes = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]
    if not batch_sizes or any(b < 1 for b in batch_sizes):
        raise ValueError(f"Invalid --batch-sizes: {args.batch_sizes!r}")
    if args.n_repeats < 1:
        raise ValueError(f"Invalid --n-repeats: {args.n_repeats}")

    t_start = datetime.now(timezone.utc).isoformat()
    print(f"Building benchmark HaloModel (quick={args.quick}, n_ell={args.n_ell})...")
    model, params, diff_names, t_init_s = _build_benchmark_model(
        repo_root, n_ell=args.n_ell, quick=args.quick
    )
    theta0 = model.to_vector(params, names=diff_names)
    print(
        f"Init cache: {t_init_s * 1e3:.1f} ms | "
        f"grid=(Nz={model.grid.Nz}, Nk={model.grid.Nk}, NMh={model.grid.NMh}, Nell={model.ell.size}) | "
        f"n_params={len(diff_names)}"
    )

    def fwd_vec(theta: jax.Array) -> jax.Array:
        return model.predict_vector(theta, param_names=diff_names, base_params=params)

    # 1. Eager forward (and surface any concrete OOB warnings once)
    t0 = time.perf_counter()
    v_eager = fwd_vec(theta0)
    v_eager.block_until_ready()
    eager_ms = (time.perf_counter() - t0) * 1e3
    print(f"Eager forward:        {eager_ms:8.2f} ms  (vector len={v_eager.size})")

    # 2. JIT compile + warm forward
    jit_fwd = jax.jit(fwd_vec)
    t0 = time.perf_counter()
    v_jit = jit_fwd(theta0)
    v_jit.block_until_ready()
    fwd_compile_ms = (time.perf_counter() - t0) * 1e3

    fwd_times: list[float] = []
    for i in range(args.n_repeats):
        th = theta0.at[0].add(1e-5 * (i % 5))
        t0 = time.perf_counter()
        out = jit_fwd(th)
        out.block_until_ready()
        fwd_times.append(time.perf_counter() - t0)
    fwd_stats = _time_stats(fwd_times)
    print(
        f"JIT forward:  compile={fwd_compile_ms:8.1f} ms | "
        f"warm median={fwd_stats['median_ms']:7.3f} ms (speedup={eager_ms / fwd_stats['median_ms']:.1f}x)"
    )

    # Parity check: eager vs JIT
    v_e_np = np.asarray(v_eager, dtype=np.float64)
    v_j_np = np.asarray(v_jit, dtype=np.float64)
    denom = np.maximum(np.abs(v_e_np), 1e-300)
    eager_vs_jit_max_rel = float(np.max(np.abs(v_e_np - v_j_np) / denom))
    all_finite_fwd = bool(np.all(np.isfinite(v_j_np)))
    print(f"Parity eager vs JIT:  max_rel={eager_vs_jit_max_rel:.3e} | all_finite={all_finite_fwd}")

    # 3. value_and_grad (exact HMC/NUTS leapfrog step cost; perturbed ref ensures non-zero grad)
    ref_data = 0.99 * jax.lax.stop_gradient(v_jit)
    scale = jnp.maximum(jnp.abs(ref_data), 1e-12)

    def chi2_loss(theta: jax.Array) -> jax.Array:
        pred = fwd_vec(theta)
        r = (pred - ref_data) / scale
        return 0.5 * jnp.sum(r * r)

    jit_vag = jax.jit(jax.value_and_grad(chi2_loss))
    t0 = time.perf_counter()
    val0, grad0 = jit_vag(theta0)
    val0.block_until_ready()
    grad0.block_until_ready()
    vag_compile_ms = (time.perf_counter() - t0) * 1e3

    vag_times: list[float] = []
    grad_finite = bool(np.all(np.isfinite(np.asarray(grad0))))
    for i in range(args.n_repeats):
        th = theta0.at[0].add(1e-4 * (i + 1))
        t0 = time.perf_counter()
        v_i, g_i = jit_vag(th)
        v_i.block_until_ready()
        g_i.block_until_ready()
        vag_times.append(time.perf_counter() - t0)
        grad_finite = grad_finite and bool(np.all(np.isfinite(np.asarray(g_i))))
    grad_nonzero = bool(np.any(np.abs(np.asarray(grad0)) > 0.0))
    vag_stats = _time_stats(vag_times)
    print(
        f"value_and_grad: comp={vag_compile_ms:8.1f} ms | "
        f"warm median={vag_stats['median_ms']:7.3f} ms | finite={grad_finite} | nonzero={grad_nonzero}"
    )

    # 4. jax.jacfwd (exact Fisher Jacobian)
    jit_jac = jax.jit(jax.jacfwd(fwd_vec))
    t0 = time.perf_counter()
    jac0 = jit_jac(theta0)
    jac0.block_until_ready()
    jac_compile_ms = (time.perf_counter() - t0) * 1e3

    jac_times: list[float] = []
    jac_finite = bool(np.all(np.isfinite(np.asarray(jac0))))
    n_jac_rep = max(1, min(args.n_repeats, 10))
    for i in range(n_jac_rep):
        th = theta0.at[0].add(1e-4 * (i + 1))
        t0 = time.perf_counter()
        j_i = jit_jac(th)
        j_i.block_until_ready()
        jac_times.append(time.perf_counter() - t0)
        jac_finite = jac_finite and bool(np.all(np.isfinite(np.asarray(j_i))))
    jac_stats = _time_stats(jac_times)
    print(
        f"jacfwd ({len(diff_names)}p):  compile={jac_compile_ms:8.1f} ms | "
        f"warm median={jac_stats['median_ms']:7.3f} ms | finite={jac_finite}"
    )

    # 5. jax.vmap batch scaling (parallel HMC chains)
    vmap_results: dict[str, Any] = {}
    rng = np.random.default_rng(42)
    for bsz in batch_sizes:
        deltas = rng.normal(0.0, 1e-3, size=(bsz, len(diff_names)))
        theta_batch = theta0[None, :] + jnp.asarray(deltas, dtype=jnp.float64)
        jit_vm = jax.jit(jax.vmap(fwd_vec))
        t0 = time.perf_counter()
        vb = jit_vm(theta_batch)
        vb.block_until_ready()
        comp_ms = (time.perf_counter() - t0) * 1e3

        n_b_rep = max(1, min(args.n_repeats, 10))
        b_times: list[float] = []
        for i in range(n_b_rep):
            tb = theta_batch + 1e-5 * i
            t0 = time.perf_counter()
            vb = jit_vm(tb)
            vb.block_until_ready()
            b_times.append(time.perf_counter() - t0)
        b_stats = _time_stats(b_times)
        per_chain_ms = b_stats["median_ms"] / bsz
        vmap_results[str(bsz)] = {
            "batch_size": bsz,
            "compile_ms": comp_ms,
            **b_stats,
            "median_per_chain_ms": per_chain_ms,
            "all_finite": bool(np.all(np.isfinite(np.asarray(vb)))),
        }
        print(
            f"vmap(B={bsz:2d}):   compile={comp_ms:8.1f} ms | "
            f"warm median={b_stats['median_ms']:7.3f} ms ({per_chain_ms:6.3f} ms/chain)"
        )

    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    t_end = datetime.now(timezone.utc).isoformat()
    filter_dir = repo_root / "data" / "minimal" / "filters"

    results: dict[str, Any] = {
        "schema_version": 1,
        "timestamps": {"start_utc": t_start, "end_utc": t_end},
        "provenance": {
            "git": _git_provenance(repo_root),
            "python": sys.version.split()[0],
            "packages": {
                "galCIB": _pkg_version("galCIB"),
                "jax": _pkg_version("jax"),
                "jaxlib": _pkg_version("jaxlib"),
                "numpy": _pkg_version("numpy"),
                "scipy": _pkg_version("scipy"),
                "camb": _pkg_version("camb"),
            },
            "inputs": {
                "filter_dir": str(filter_dir),
                "filter_sha256": _sha256_dir(filter_dir),
            },
            "prng_seed": 42,
            "x64_enabled": bool(jax.config.jax_enable_x64),
        },
        "hardware": {
            **dev_info,
            "peak_rss_mb": float(peak_rss_mb),
            "gpu_memory_stats": _gpu_memory_stats(),
        },
        "config": {
            "quick": bool(args.quick),
            "Nz": int(model.grid.Nz),
            "Nk": int(model.grid.Nk),
            "NMh": int(model.grid.NMh),
            "Nell": int(model.ell.size),
            "n_bins": len(model.galaxy_bins),
            "n_cib_bands": int(model.cib_n_bands),
            "n_data": int(v_eager.size),
            "n_diff_params": len(diff_names),
            "diff_params": diff_names,
            "batch_sizes": batch_sizes,
            "n_repeats": int(args.n_repeats),
        },
        "timings": {
            "init_cache_ms": float(t_init_s * 1e3),
            "eager_forward_ms": float(eager_ms),
            "jit_forward": {"compile_ms": float(fwd_compile_ms), **fwd_stats},
            "jit_value_and_grad": {"compile_ms": float(vag_compile_ms), **vag_stats},
            "jit_jacfwd": {"compile_ms": float(jac_compile_ms), **jac_stats},
            "jit_vmap": vmap_results,
        },
        "parity": {
            "eager_vs_jit_max_rel": eager_vs_jit_max_rel,
            "forward_all_finite": all_finite_fwd,
            "value_and_grad_finite": grad_finite,
            "value_and_grad_nonzero": grad_nonzero,
            "jacfwd_finite": jac_finite,
        },
    }

    dest = args.out / "gpu_bench_results.json"
    tmp = dest.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
        fh.write("\n")
    os.replace(tmp, dest)
    print(f"Wrote results atomically to {dest} (peak RSS {peak_rss_mb:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
