"""Two-tier smoke tests for tutorial notebooks in ``examples/``.

Always-on tests run fast (< 1 s) static ``nbformat`` hygiene checks in default
``pytest`` / CI. Full headless execution (using isolated ``nbconvert``
subprocesses with inline PNG rendering, or ``GALCIB_NOTEBOOK_AGG=1`` for Agg)
is opt-in via::

    GALCIB_RUN_EXAMPLES=1 JAX_PLATFORMS=cpu \\
      uv run pytest test/test_examples_smoke.py -q
"""

import importlib.util
import os
from pathlib import Path
import re
import subprocess
import sys

import nbformat
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXAMPLES_DIR = _REPO_ROOT / "examples"
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "check_examples.py"
_MAX_KB = 500.0
_FORBIDDEN_PATH_RE = re.compile(r"(/global/|/pscratch/|/Users/|/home/)")
_EXPECTED_NOTEBOOKS: tuple[str, ...] = (
    "01_quickstart_halomodel.ipynb",
    "02_halo_physics_and_mass_defs.ipynb",
    "03_custom_models_and_tracers.ipynb",
    "04_autodiff_fisher_and_hmc.ipynb",
    "05_jit_vmap_and_gpu.ipynb",
)


def _load_checker_module():
    spec = importlib.util.spec_from_file_location("check_examples", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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


def test_expected_notebooks_exist_and_no_checkpoints() -> None:
    """All 5 tutorial notebooks exist with zero .ipynb_checkpoints directories."""
    assert _EXAMPLES_DIR.is_dir(), f"Missing {_EXAMPLES_DIR}"
    missing = [n for n in _EXPECTED_NOTEBOOKS if not (_EXAMPLES_DIR / n).is_file()]
    assert not missing, f"Missing example notebooks: {missing}"
    checkpoints = list(_EXAMPLES_DIR.rglob(".ipynb_checkpoints"))
    assert not checkpoints, f"Forbidden .ipynb_checkpoints found: {checkpoints}"


def test_notebooks_valid_nbformat_and_under_size_limit() -> None:
    """Every tutorial notebook (including any extras) is valid nbformat v4 and < 500 KB."""
    oversized: list[str] = []
    paths = sorted(set(_EXAMPLES_DIR.glob("*.ipynb")) | {_EXAMPLES_DIR / n for n in _EXPECTED_NOTEBOOKS})
    for path in paths:
        size_kb = path.stat().st_size / 1024.0
        if size_kb > _MAX_KB:
            oversized.append(f"{path.name} ({size_kb:.1f} KB)")
        nb = nbformat.read(path, as_version=4)
        nbformat.validate(nb)
        assert len(nb.cells) > 0, f"{path.name} has no cells"
    assert not oversized, f"Notebooks exceed {_MAX_KB:.0f} KB: {oversized}"


def test_notebooks_have_clean_executed_outputs() -> None:
    """Every non-empty code cell is executed with zero error outputs."""
    issues: list[str] = []
    for path in sorted(_EXAMPLES_DIR.glob("*.ipynb")):
        nb = nbformat.read(path, as_version=4)
        for idx, cell in enumerate(nb.cells):
            if cell.get("cell_type") != "code":
                continue
            if cell.get("source", "").strip() and cell.get("execution_count") is None:
                issues.append(f"{path.name} cell {idx}: unexecuted")
            for out in cell.get("outputs", []):
                if out.get("output_type") == "error":
                    issues.append(f"{path.name} cell {idx}: {out.get('ename')}: {out.get('evalue')}")
    assert not issues, f"Notebook execution issues: {issues}"


def test_notebooks_have_no_hardcoded_paths() -> None:
    """No notebook cell source or output contains user/NERSC absolute paths."""
    hits: list[str] = []
    for path in sorted(_EXAMPLES_DIR.glob("*.ipynb")):
        nb = nbformat.read(path, as_version=4)
        for idx, cell in enumerate(nb.cells):
            if _FORBIDDEN_PATH_RE.search(cell.get("source", "")):
                hits.append(f"{path.name} cell {idx} (source)")
            for text in _iter_output_texts(cell):
                if _FORBIDDEN_PATH_RE.search(text):
                    hits.append(f"{path.name} cell {idx} (output)")
    assert not hits, f"Hardcoded paths found in notebooks: {hits}"


def test_check_examples_script_dry_check() -> None:
    """scripts/check_examples.py static validation passes cleanly."""
    proc = subprocess.run(
        [sys.executable, str(_SCRIPT_PATH)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"check_examples.py failed:\n{proc.stdout}\n{proc.stderr}"


@pytest.mark.skipif(
    os.environ.get("GALCIB_RUN_EXAMPLES") != "1",
    reason="Set GALCIB_RUN_EXAMPLES=1 to execute all example notebooks headlessly",
)
def test_execute_all_example_notebooks() -> None:
    """Opt-in full end-to-end execution of every tutorial notebook."""
    checker = _load_checker_module()
    for name in _EXPECTED_NOTEBOOKS:
        _, errs = checker.execute_notebook(_EXAMPLES_DIR / name, timeout=240, in_place=False)
        assert not errs, f"{name} execution errors: {errs}"
