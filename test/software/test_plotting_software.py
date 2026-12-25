"""Software unit tests for ``galCIB.plotting`` (lazy matplotlib, Agg backend)."""

import builtins
import math
import os
from pathlib import Path
import re
import subprocess
import sys

import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np
import pytest

import galCIB
from galCIB.inference import FisherResult, fisher_diagnostics
from galCIB.plotting import (
    plot_cls,
    plot_fisher_ellipse,
    plot_profiles,
    plot_windows,
)
from galCIB.powerspectra.cl import AngularPowerSpectrum


def _make_spectrum(
    shape: tuple[int, ...],
    *,
    tracer_a: str = "elg",
    tracer_b: str = "elg",
    units: str = "sr",
    is_auto: bool = True,
    sign_pattern: np.ndarray | None = None,
    shot_val: float = 0.0,
) -> AngularPowerSpectrum:
    ell = np.geomspace(20.0, 2000.0, shape[-1])
    base = np.broadcast_to(1e-6 * (ell / 100.0) ** -1.2, shape).copy()
    if sign_pattern is not None:
        base = base * sign_pattern
    cl_1h = 0.3 * base
    cl_2h = 0.7 * base
    cl_clust = cl_1h + cl_2h
    cl_shot = np.full(shape, shot_val, dtype=np.float64)
    return AngularPowerSpectrum(
        ell=jnp.asarray(ell),
        cl_1h=jnp.asarray(cl_1h),
        cl_2h=jnp.asarray(cl_2h),
        cl_clust=jnp.asarray(cl_clust),
        cl_shot=jnp.asarray(cl_shot),
        cl_tot=jnp.asarray(cl_clust + cl_shot),
        tracer_a=tracer_a,
        tracer_b=tracer_b,
        is_auto=is_auto,
        units=units,
        cib_units="Jy/sr",
        limber_offset=0.5,
        interp_mode="log_log",
        oob_policy="zero",
        color_corrected=False,
        color_correct_shot_noise=True,
        decomposition="halo_model",
        projection="limber",
        n_channels_a=shape[0] if len(shape) == 3 else 1,
        n_channels_b=shape[1] if len(shape) == 3 else (shape[0] if len(shape) == 2 else 1),
        squeezed=True,
        n_ch_dims=len(shape) - 1,
    )


def test_import_galcib_does_not_import_matplotlib() -> None:
    """Importing galCIB or galCIB.plotting must keep matplotlib unloaded."""
    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, galCIB, galCIB.plotting; assert 'matplotlib' not in sys.modules",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"matplotlib loaded on import galCIB: {proc.stderr}"


def test_lazy_matplotlib_importerror_message(monkeypatch: pytest.MonkeyPatch) -> None:
    """All 4 helpers raise an actionable ImportError when matplotlib is unavailable."""
    real_import = builtins.__import__

    def _block_mpl(name: str, *args, **kwargs):
        if name == "matplotlib" or name.startswith("matplotlib."):
            raise ImportError("blocked for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_mpl)
    spec = _make_spectrum((10,))
    cov = np.eye(2)

    for call in (
        lambda: plot_windows(np.linspace(0.1, 1.0, 5), {"g": np.ones(5)}),
        lambda: plot_cls(spec),
        lambda: plot_profiles(np.logspace(-2, 1, 5), {"nfw": np.ones(5)}),
        lambda: plot_fisher_ellipse(cov, center=[0.0, 0.0]),
    ):
        with pytest.raises(ImportError, match=r"matplotlib is required for galCIB\.plotting"):
            call()


def test_plot_windows_normalized_and_unnormalized(synthetic_grid) -> None:
    """Supports CosmologyGrid/raw z, 1D/2D kernels, normalize toggle, zero safety, and ax reuse."""
    nz = synthetic_grid.Nz
    w_g = np.exp(-0.5 * ((synthetic_grid.z - 1.0) / 0.3) ** 2) * 5.0
    w_cib = np.stack([2.0 * w_g, 0.0 * w_g], axis=0)

    fig, ax = plot_windows(synthetic_grid, {"elg": w_g, "cib": w_cib}, normalize=True)
    assert len(ax.lines) == 3
    assert np.isclose(np.max(np.abs(ax.lines[0].get_ydata())), 1.0)
    assert np.all(ax.lines[2].get_ydata() == 0.0)
    assert [ln.get_label() for ln in ax.lines] == ["elg", "cib[0]", "cib[1]"]
    assert "Normalized" in ax.get_ylabel()

    fig2, ax2 = plot_windows(np.asarray(synthetic_grid.z), {"raw": np.ones(nz) * 3.0}, normalize=False, ax=ax)
    assert fig2 is fig and ax2 is ax
    assert len(ax.lines) == 4
    assert np.allclose(ax.lines[3].get_ydata(), 3.0)
    plt.close(fig)


def test_plot_windows_validation_errors() -> None:
    """Rejects empty mappings, non-1D z, and shape mismatches without leaking figures."""
    n_before = len(plt.get_fignums())
    with pytest.raises(ValueError, match="non-empty mapping"):
        plot_windows(np.linspace(0.1, 1.0, 5), {})
    with pytest.raises(ValueError, match="1D array"):
        plot_windows(np.ones((2, 3)), {"g": np.ones(3)})
    with pytest.raises(ValueError, match="does not match z shape"):
        plot_windows(np.linspace(0.1, 1.0, 5), {"g": np.ones(4)})
    with pytest.raises(ValueError, match="1D or 2D"):
        plot_windows(np.linspace(0.1, 1.0, 5), {"g": np.ones((2, 2, 5))})
    assert len(plt.get_fignums()) == n_before


def test_plot_cls_single_mapping_and_ell_factors() -> None:
    """Covers single spectrum, dict mapping, ell_factor 0/1/2, show_components, and ax reuse."""
    sp_gg = _make_spectrum((12,), shot_val=1e-7)
    sp_gI = _make_spectrum((12,), tracer_a="elg", tracer_b="cib", units="Jy", is_auto=False)

    fig, ax = plot_cls(sp_gg, show_components=True, ell_factor=2, title="ELG auto")
    assert len(ax.lines) == 4  # tot, 2h, 1h, shot
    ell = np.asarray(sp_gg.ell)
    expected_tot = ell * (ell + 1.0) / (2.0 * np.pi) * np.asarray(sp_gg.cl_tot)
    assert np.allclose(ax.lines[0].get_ydata(), expected_tot)
    assert r"\mathrm{sr}" in ax.get_ylabel()
    assert ax.get_xscale() == "log" and ax.get_yscale() == "log"
    assert ax.get_title() == "ELG auto"

    fig2, ax2 = plot_cls({("elg", "elg"): sp_gg, ("elg", "cib"): sp_gI}, ell_factor=1, ax=ax)
    assert fig2 is fig and ax2 is ax
    assert len(ax.lines) == 6
    plt.close(fig)

    fig3, ax3 = plot_cls(_make_spectrum((12,), shot_val=0.0), show_components=True, logy=False)
    assert len(ax3.lines) == 3  # shot omitted when strictly zero
    assert ax3.get_yscale() == "linear"
    plt.close(fig3)


def test_plot_cls_multichannel_and_signed_logy() -> None:
    """Handles 2D/3D channel selection, labels, and dashed (-) negative curves under logy."""
    sp_2d = _make_spectrum((3, 10), tracer_a="elg", tracer_b="cib", units="Jy", is_auto=False)
    fig, ax = plot_cls(sp_2d, channels=[0, 2], channel_labels=["353", "545", "857"])
    assert [ln.get_label() for ln in ax.lines] == ["elg × cib [353]", "elg × cib [857]"]
    plt.close(fig)

    sp_3d = _make_spectrum((2, 2, 10), tracer_a="cib", tracer_b="cib", units="Jy^2/sr", is_auto=True)
    fig2, ax2 = plot_cls(sp_3d, channel_labels=["353", "545"])
    assert len(ax2.lines) == 3  # upper triangle: (0,0), (0,1), (1,1)
    assert [ln.get_label() for ln in ax2.lines] == [
        "cib × cib [353×353]",
        "cib × cib [353×545]",
        "cib × cib [545×545]",
    ]
    plt.close(fig2)

    signs = np.array([-1, -1, -1, 1, 1, 1, 1, 1, 1, 1], dtype=np.float64)
    sp_signed = _make_spectrum((10,), tracer_a="elg", tracer_b="cib", units="Jy", is_auto=False, sign_pattern=signs)
    fig3, ax3 = plot_cls(sp_signed, logy=True, linestyle="-.")
    assert len(ax3.lines) == 2
    assert ax3.lines[1].get_linestyle() == "--"
    assert ax3.lines[1].get_label().endswith("(-)")
    assert np.all(ax3.lines[1].get_ydata()[:3] > 0.0)
    assert np.all(np.isnan(ax3.lines[1].get_ydata()[3:]))
    plt.close(fig3)

    sp_all_neg = _make_spectrum((10,), tracer_a="elg", tracer_b="cib", units="Jy", is_auto=False, sign_pattern=-np.ones(10))
    fig4, ax4 = plot_cls(sp_all_neg, logy=True)
    assert len(ax4.lines) == 1
    assert ax4.lines[0].get_linestyle() == "--"
    assert ax4.lines[0].get_label().endswith("(-)")
    plt.close(fig4)


def test_plot_cls_validation_errors() -> None:
    """Rejects bad options, channels, asymmetric labels, and leaks zero figures."""
    n_before = len(plt.get_fignums())
    sp_1d = _make_spectrum((8,))
    sp_2d = _make_spectrum((2, 8), tracer_a="elg", tracer_b="cib", units="Jy", is_auto=False)
    sp_asym = _make_spectrum((2, 3, 8), tracer_a="a", tracer_b="b", units="sr", is_auto=False)

    with pytest.raises(ValueError, match="component"):
        plot_cls(sp_1d, component="cl_bogus")
    with pytest.raises(ValueError, match="ell_factor"):
        plot_cls(sp_1d, ell_factor=3)
    with pytest.raises(ValueError, match="single AngularPowerSpectrum"):
        plot_cls({"a": sp_1d}, show_components=True)
    with pytest.raises(ValueError, match="single resolved channel"):
        plot_cls(sp_2d, show_components=True)
    with pytest.raises(TypeError, match="AngularPowerSpectrum"):
        plot_cls({})
    with pytest.raises(IndexError, match="out of range"):
        plot_cls(sp_2d, channels=5)
    with pytest.raises(ValueError, match="1D AngularPowerSpectrum"):
        plot_cls(sp_1d, channels=0)
    with pytest.raises(ValueError, match="must not be empty"):
        plot_cls(sp_2d, channels=[])
    with pytest.raises(ValueError, match="sequence of 2 strings"):
        plot_cls(sp_2d, channel_labels="ab")
    with pytest.raises(ValueError, match="Asymmetric 3D spectrum"):
        plot_cls(sp_asym, channel_labels=["a", "b", "c"])
    assert len(plt.get_fignums()) == n_before


def test_plot_profiles_grid_units_and_validation(synthetic_grid, synthetic_grid_h) -> None:
    """Auto-labels k units for use_little_h=False/True and validates shapes."""
    nk = synthetic_grid.Nk
    fig1, ax1 = plot_profiles(synthetic_grid, {"nfw": np.linspace(1.0, 0.1, nk)}, logx=True, logy=True)
    assert r"\mathrm{cMpc}^{-1}" in ax1.get_xlabel()
    assert "h\\," not in ax1.get_xlabel()
    assert ax1.get_xscale() == "log" and ax1.get_yscale() == "log"

    fig2, ax2 = plot_profiles(synthetic_grid_h, {"mixed": np.linspace(1.0, 0.2, nk)}, ax=ax1)
    assert fig2 is fig1 and ax2 is ax1
    assert r"h\,\mathrm{cMpc}^{-1}" in ax2.get_xlabel()
    plt.close(fig1)
    fig2_own, ax2_own = plot_profiles(synthetic_grid_h, {"mixed": np.linspace(1.0, 0.2, nk)})
    assert r"h\,\mathrm{cMpc}^{-1}" in ax2_own.get_xlabel()
    plt.close(fig2_own)

    n_before = len(plt.get_fignums())
    with pytest.raises(ValueError, match="non-empty mapping"):
        plot_profiles(np.logspace(-2, 1, 5), {})
    with pytest.raises(ValueError, match="does not match k shape"):
        plot_profiles(np.logspace(-2, 1, 5), {"nfw": np.ones(4)})
    assert len(plt.get_fignums()) == n_before


def test_plot_fisher_ellipse_result_diagnostics_and_raw_cov() -> None:
    """Matches analytical eigenvalues x sqrt(-2 ln erfc(n/sqrt(2))) across all 3 input types."""
    cov = np.array([[4.0, 1.2], [1.2, 1.0]], dtype=np.float64)
    w = np.linalg.cholesky(np.linalg.inv(cov)).T
    fisher = w.T @ w
    res = FisherResult(
        fisher=jnp.asarray(fisher),
        jacobian=jnp.asarray(w),
        whitened_jacobian=jnp.asarray(w),
        theta0=jnp.asarray([12.5, 0.8]),
        param_names=("log10_M1", "alpha"),
    )
    diag = fisher_diagnostics(res)
    evals, evecs = np.linalg.eigh(cov)
    expected_angle = math.degrees(math.atan2(float(evecs[1, 1]), float(evecs[0, 1])))
    r1 = math.sqrt(-2.0 * math.log(math.erfc(1.0 / math.sqrt(2.0))))
    r2 = math.sqrt(-2.0 * math.log(math.erfc(2.0 / math.sqrt(2.0))))

    fig1, ax1 = plot_fisher_ellipse(res, params=("log10_M1", "alpha"), nsigma=(1.0, 2.0), label="fit")
    patches = [p for p in ax1.patches if isinstance(p, Ellipse)]
    assert len(patches) == 2
    # Largest nsigma drawn first, inner (1-sigma) on top.
    assert np.isclose(patches[0].width, 2.0 * r2 * math.sqrt(evals[1]), rtol=1e-10)
    assert np.isclose(patches[0].height, 2.0 * r2 * math.sqrt(evals[0]), rtol=1e-10)
    assert np.isclose(patches[0].angle, expected_angle, rtol=1e-10)
    assert np.isclose(patches[1].width, 2.0 * r1 * math.sqrt(evals[1]), rtol=1e-10)
    assert np.isclose(patches[1].angle, expected_angle, rtol=1e-10)
    assert np.allclose(patches[1].center, [12.5, 0.8])
    assert ax1.get_xlabel() == "log10_M1" and ax1.get_ylabel() == "alpha"
    plt.close(fig1)

    fig2, ax2 = plot_fisher_ellipse(diag, center=[12.5, 0.8], params=(0, 1))
    assert len([p for p in ax2.patches if isinstance(p, Ellipse)]) == 2
    plt.close(fig2)

    fig3, ax3 = plot_fisher_ellipse(cov, center=[1.0, -2.0], nsigma=(1.0,), fill=False, labels=("x", "y"))
    ell_p = next(p for p in ax3.patches if isinstance(p, Ellipse))
    assert np.allclose(ell_p.center, [1.0, -2.0])
    assert ax3.get_xlabel() == "x" and ax3.get_ylabel() == "y"
    plt.close(fig3)


def test_plot_fisher_ellipse_validation_errors() -> None:
    """Rejects invalid center, small-scale non-symmetric/non-PSD cov, bad nsigma, and duplicate params."""
    cov = np.eye(2)
    with pytest.raises(ValueError, match="center is required"):
        plot_fisher_ellipse(cov)
    with pytest.raises(ValueError, match="finite"):
        plot_fisher_ellipse(cov, center=[np.nan, 0.0])
    with pytest.raises(ValueError, match=r"shape \(2, 2\)"):
        plot_fisher_ellipse(np.eye(3), center=[0.0, 0.0])
    with pytest.raises(ValueError, match="symmetric"):
        plot_fisher_ellipse(np.array([[1e-13, 5e-13], [0.0, 1e-13]]), center=[0.0, 0.0])
    with pytest.raises(ValueError, match="positive semidefinite"):
        plot_fisher_ellipse(np.array([[1e-11, 2e-11], [2e-11, 1e-11]]), center=[0.0, 0.0])
    with pytest.raises(ValueError, match="nsigma"):
        plot_fisher_ellipse(cov, center=[0.0, 0.0], nsigma=(0.0,))

    res = FisherResult(
        fisher=jnp.eye(2),
        jacobian=jnp.eye(2),
        whitened_jacobian=jnp.eye(2),
        theta0=jnp.zeros(2),
        param_names=("a", "b"),
    )
    with pytest.raises(KeyError, match="Unknown parameter"):
        plot_fisher_ellipse(res, params=("a", "missing"))
    with pytest.raises(ValueError, match="two distinct parameters"):
        plot_fisher_ellipse(res, params=("a", "a"))


def test_plotting_reexports_and_relative_imports() -> None:
    """All 4 helpers are re-exported from galCIB and use only relative internal imports."""
    for name in ("plot_windows", "plot_cls", "plot_profiles", "plot_fisher_ellipse"):
        assert name in galCIB.__all__
        assert hasattr(galCIB, name)

    src = Path(galCIB.__file__).resolve().parent / "plotting.py"
    text = src.read_text(encoding="utf-8")
    assert not re.search(r"^\s*(from|import)\s+galCIB\b", text, flags=re.MULTILINE)
    assert not re.search(r"(/global/|/pscratch/|/Users/|/home/)", text)
