"""Static hygiene checker and isolated headless executor for ``examples/*.ipynb``.

Usage:
    # Fast static check (nbformat v4, size, clean executed outputs, no hardcoded paths)
    .venv/bin/python scripts/check_examples.py

    # Execute all notebooks cleanly in-place via isolated subprocesses
    .venv/bin/python scripts/check_examples.py --execute --in-place
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time

import nbformat

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = REPO_ROOT / "examples"
FORBIDDEN_PATH_RE = re.compile(r"(/global/|/pscratch/|/Users/|/home/)")
EXPECTED_NOTEBOOKS: tuple[str, ...] = (
    "01_quickstart_halomodel.ipynb",
    "02_halo_physics_and_mass_defs.ipynb",
    "03_custom_models_and_tracers.ipynb",
    "04_autodiff_fisher_and_hmc.ipynb",
    "05_jit_vmap_and_gpu.ipynb",
)


def _default_cpu_env() -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("HOME", "/tmp")
    env.setdefault("MPLCONFIGDIR", "/tmp/mpl")
    # Default to inline PNG rendering so executed notebooks embed figures for RTD/GitHub.
    env["MPLBACKEND"] = (
        "Agg"
        if os.environ.get("GALCIB_NOTEBOOK_AGG") == "1"
        else "module://matplotlib_inline.backend_inline"
    )
    env["JAX_PLATFORMS"] = "cpu"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMBA_NUM_THREADS"] = "1"
    env["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    return env


def _iter_output_texts(cell: dict) -> list[str]:
    texts: list[str] = []
    for out in cell.get("outputs", []):
        if "text" in out:
            texts.append(out["text"] if isinstance(out["text"], str) else "".join(out["text"]))
        if "traceback" in out:
            texts.append("\n".join(out["traceback"]))
        data = out.get("data", {})
        if "text/plain" in data:
            tp = data["text/plain"]
            texts.append(tp if isinstance(tp, str) else "".join(tp))
    return texts


def validate_notebook(
    path: Path,
    *,
    max_kb: float = 500.0,
    require_executed: bool = True,
) -> list[str]:
    """Validate a single notebook file (source and outputs) and return error strings."""
    errors: list[str] = []
    if not path.is_file():
        return [f"{path.name}: file not found"]

    size_kb = path.stat().st_size / 1024.0
    if size_kb > max_kb:
        errors.append(f"{path.name}: size {size_kb:.1f} KB exceeds limit {max_kb:.1f} KB")

    try:
        nb = nbformat.read(path, as_version=4)
        nbformat.validate(nb)
    except Exception as exc:
        errors.append(f"{path.name}: invalid nbformat v4 ({exc})")
        return errors

    for idx, cell in enumerate(nb.cells):
        src = cell.get("source", "")
        if FORBIDDEN_PATH_RE.search(src):
            errors.append(f"{path.name} cell {idx}: source contains hardcoded absolute path")
        if cell.get("cell_type") != "code":
            continue
        if require_executed and cell.get("execution_count") is None and src.strip():
            errors.append(f"{path.name} cell {idx}: code cell not executed")
        for out_text in _iter_output_texts(cell):
            if FORBIDDEN_PATH_RE.search(out_text):
                errors.append(f"{path.name} cell {idx}: output contains hardcoded absolute path")
        for out in cell.get("outputs", []):
            if out.get("output_type") == "error":
                errors.append(
                    f"{path.name} cell {idx}: error output {out.get('ename', 'Error')}: {out.get('evalue', '')}"
                )
    return errors


def execute_notebook(
    path: Path,
    *,
    timeout: int = 240,
    cell_timeout: int | None = None,
    in_place: bool = False,
) -> tuple[float, list[str]]:
    """Execute a notebook in an isolated subprocess group with hard wall-clock timeout."""
    path = path.resolve()
    env = _default_cpu_env()
    eff_cell_timeout = timeout if cell_timeout is None else cell_timeout
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        out_path = path if in_place else Path(tmp) / path.name
        cmd = [
            sys.executable,
            "-m",
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            f"--ExecutePreprocessor.timeout={eff_cell_timeout}",
            "--ExecutePreprocessor.kernel_name=python3",
            "--output-dir",
            str(out_path.parent),
            "--output",
            out_path.name,
            str(path),
        ]
        proc = subprocess.Popen(
            cmd,
            env=env,
            cwd=str(path.parent),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=timeout + 30)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
            return time.perf_counter() - t0, [
                f"{path.name}: timed out after {timeout + 30} s (killed process group)"
            ]
        elapsed = time.perf_counter() - t0
        if proc.returncode != 0:
            detail = (stderr or stdout).strip()[-1000:]
            return elapsed, [f"{path.name}: nbconvert failed (rc={proc.returncode}): {detail}"]
        nb = nbformat.read(out_path, as_version=4)
    errors: list[str] = []
    for idx, cell in enumerate(nb.cells):
        if cell.get("cell_type") != "code":
            continue
        for out in cell.get("outputs", []):
            if out.get("output_type") == "error":
                errors.append(f"{path.name} cell {idx}: {out.get('ename')}: {out.get('evalue')}")
    return elapsed, errors


def check_directory(
    examples_dir: Path = EXAMPLES_DIR,
    *,
    max_kb: float = 500.0,
    require_executed: bool = True,
) -> list[str]:
    """Validate checkpoints, expected notebooks, and any extra ``*.ipynb`` files."""
    errors: list[str] = []
    if not examples_dir.is_dir():
        return [f"Missing examples directory: {examples_dir}"]
    ckpts = list(examples_dir.rglob(".ipynb_checkpoints"))
    if ckpts:
        errors.append(f"Found forbidden .ipynb_checkpoints: {[str(p) for p in ckpts]}")
    paths = sorted(set(examples_dir.glob("*.ipynb")) | {examples_dir / n for n in EXPECTED_NOTEBOOKS})
    for p in paths:
        errors.extend(validate_notebook(p, max_kb=max_kb, require_executed=require_executed))
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebooks", nargs="*", help="Optional notebook paths (default: all).")
    parser.add_argument("--execute", action="store_true", help="Execute notebooks headlessly.")
    parser.add_argument("--in-place", action="store_true", help="Write executed outputs in-place.")
    parser.add_argument("--max-kb", type=float, default=500.0, help="Max notebook size in KB.")
    parser.add_argument("--timeout", type=int, default=240, help="Total timeout per notebook [s].")
    parser.add_argument("--cell-timeout", type=int, default=None, help="Per-cell timeout [s] (default: --timeout).")
    args = parser.parse_args(argv)

    paths = (
        [Path(p) for p in args.notebooks]
        if args.notebooks
        else sorted(set(EXAMPLES_DIR.glob("*.ipynb")) | {EXAMPLES_DIR / n for n in EXPECTED_NOTEBOOKS})
    )
    all_errors: list[str] = []

    if args.execute:
        for p in paths:
            elapsed, errs = execute_notebook(
                p, timeout=args.timeout, cell_timeout=args.cell_timeout, in_place=args.in_place
            )
            size_kb = p.stat().st_size / 1024.0 if p.is_file() else 0.0
            print(f"[executed] {p.name}: {elapsed:.1f} s ({size_kb:.1f} KB)")
            all_errors.extend(errs)

    if args.notebooks:
        for p in paths:
            errs = validate_notebook(p, max_kb=args.max_kb, require_executed=True)
            size_kb = p.stat().st_size / 1024.0 if p.is_file() else 0.0
            print(f"[{'OK' if not errs else 'FAIL'}] {p.name}: {size_kb:.1f} KB")
            all_errors.extend(errs)
    else:
        for p in paths:
            errs = validate_notebook(p, max_kb=args.max_kb, require_executed=True)
            size_kb = p.stat().st_size / 1024.0 if p.is_file() else 0.0
            print(f"[{'OK' if not errs else 'FAIL'}] {p.name}: {size_kb:.1f} KB")
        all_errors.extend(check_directory(EXAMPLES_DIR, max_kb=args.max_kb, require_executed=True))

    if all_errors:
        for err in sorted(set(all_errors)):
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
