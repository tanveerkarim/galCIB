"""Login-node validator for ``jobs/gpu_bench/bench_halomodel_gpu.py`` outputs."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate galCIB GPU benchmark JSON output.")
    parser.add_argument("out_dir", type=Path, help="Directory containing gpu_bench_results.json.")
    parser.add_argument("--allow-cpu", action="store_true", help="Permit CPU-only results.")
    args = parser.parse_args()

    path = args.out_dir / "gpu_bench_results.json"
    if not path.is_file():
        print(f"MISSING: {path}", file=sys.stderr)
        return 1

    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)

    for key in ("schema_version", "timestamps", "provenance", "hardware", "config", "timings", "parity"):
        if key not in data:
            print(f"INVALID: missing top-level key '{key}'", file=sys.stderr)
            return 1

    backend = data["hardware"]["default_backend"]
    if backend == "cpu" and not args.allow_cpu:
        print(f"INVALID: expected GPU backend, got {backend!r}", file=sys.stderr)
        return 1

    parity = data["parity"]
    max_rel = float(parity["eager_vs_jit_max_rel"])
    if not (math.isfinite(max_rel) and max_rel < 1e-10):
        print(f"INVALID: eager_vs_jit_max_rel={max_rel:.3e} >= 1e-10", file=sys.stderr)
        return 1
    for flag in ("forward_all_finite", "value_and_grad_finite", "value_and_grad_nonzero", "jacfwd_finite"):
        if not parity.get(flag, False):
            print(f"INVALID: parity.{flag} is False", file=sys.stderr)
            return 1

    if data["provenance"].get("x64_enabled") is not True:
        print("INVALID: provenance.x64_enabled must be True", file=sys.stderr)
        return 1

    t = data["timings"]
    for name, val in (
        ("init_cache_ms", t["init_cache_ms"]),
        ("eager_forward_ms", t["eager_forward_ms"]),
        ("jit_forward.median_ms", t["jit_forward"]["median_ms"]),
        ("jit_value_and_grad.median_ms", t["jit_value_and_grad"]["median_ms"]),
        ("jit_jacfwd.median_ms", t["jit_jacfwd"]["median_ms"]),
    ):
        if not (math.isfinite(float(val)) and float(val) > 0.0):
            print(f"INVALID: timing {name}={val!r}", file=sys.stderr)
            return 1
    for bsz, bs in t["jit_vmap"].items():
        if not bs.get("all_finite", False) or not (
            math.isfinite(float(bs["median_ms"])) and float(bs["median_ms"]) > 0.0
        ):
            print(f"INVALID: jit_vmap[{bsz}] failed finiteness/timing check", file=sys.stderr)
            return 1

    cfg = data["config"]
    print(f"OK: {path}")
    print(f"Backend: {backend} | Devices: {data['hardware']['devices']}")
    print(
        f"Grid: Nz={cfg['Nz']}, Nk={cfg['Nk']}, NMh={cfg['NMh']}, Nell={cfg['Nell']} "
        f"| n_bins={cfg['n_bins']}, n_cib={cfg['n_cib_bands']}, n_data={cfg['n_data']}"
    )
    print(f"Git: {data['provenance']['git']['commit'][:10]} (dirty={data['provenance']['git']['dirty']})")
    print(f"Parity: eager_vs_jit_max_rel={max_rel:.3e} | all finite=True")
    print(f"  Init cache:          {t['init_cache_ms']:8.1f} ms")
    print(f"  Eager forward:       {t['eager_forward_ms']:8.2f} ms")
    print(
        f"  Warm JIT forward:    {t['jit_forward']['median_ms']:8.3f} ms "
        f"(compile {t['jit_forward']['compile_ms']:.1f} ms, "
        f"speedup {t['eager_forward_ms']/t['jit_forward']['median_ms']:.1f}x)"
    )
    print(
        f"  Warm value_and_grad: {t['jit_value_and_grad']['median_ms']:8.3f} ms "
        f"(compile {t['jit_value_and_grad']['compile_ms']:.1f} ms)"
    )
    print(
        f"  Warm jacfwd ({cfg['n_diff_params']}p):    {t['jit_jacfwd']['median_ms']:8.3f} ms "
        f"(compile {t['jit_jacfwd']['compile_ms']:.1f} ms)"
    )
    for bsz, bs in t["jit_vmap"].items():
        print(
            f"  Warm vmap(B={int(bsz):2d}):     {bs['median_ms']:8.3f} ms "
            f"({bs['median_per_chain_ms']:.3f} ms/chain, compile {bs['compile_ms']:.1f} ms)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
