"""Minimal astronomer-friendly plotting helpers with lazy ``matplotlib`` imports.

All public functions lazily import ``matplotlib`` on first call so ``galCIB``
keeps zero mandatory plotting runtime dependencies. Inputs are validated before
creating any figure so invalid calls never leak open ``matplotlib`` figures.
Functions accept an optional ``ax`` for multi-panel composability and return
``(fig, ax)``.
"""

from collections.abc import Mapping, Sequence
import math
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .cosmology.grid import CosmologyGrid
from .inference import FisherDiagnostics, FisherResult, fisher_diagnostics
from .powerspectra.cl import AngularPowerSpectrum

__all__ = [
    "plot_windows",
    "plot_cls",
    "plot_profiles",
    "plot_fisher_ellipse",
]

_VALID_COMPONENTS: tuple[str, ...] = ("cl_tot", "cl_clust", "cl_1h", "cl_2h", "cl_shot")
_COMPONENT_STYLE: tuple[tuple[str, str, str], ...] = (
    ("cl_tot", "Total", "-"),
    ("cl_2h", "2-halo", "--"),
    ("cl_1h", "1-halo", "-."),
    ("cl_shot", "Shot noise", ":"),
)
_ELL_PREFIX: dict[int, str] = {
    0: r"$C_\ell",
    1: r"$\ell C_\ell",
    2: r"$\ell(\ell+1) C_\ell / (2\pi)",
}


def _require_pyplot() -> Any:
    """Lazily import ``matplotlib.pyplot`` with an actionable error hint."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required for galCIB.plotting; install with "
            "'pip install matplotlib' or 'uv sync --dev'."
        ) from exc
    return plt


def _resolve_ax(ax: Any | None, figsize: tuple[float, float] = (6.5, 4.2)) -> tuple[Any, Any]:
    """Return ``(fig, ax)``, creating a new figure when ``ax is None``."""
    plt = _require_pyplot()
    if ax is None:
        return plt.subplots(figsize=figsize)
    return ax.figure, ax


def _as_1d_float(arr: ArrayLike, name: str) -> np.ndarray:
    """Convert ``arr`` to a non-empty 1D ``float64`` NumPy array."""
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim != 1 or out.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D array, got shape {out.shape}.")
    return out


def _is_int_index(val: Any) -> bool:
    return isinstance(val, (int, np.integer)) and not isinstance(val, bool)


def _format_pair_label(key: str | tuple[str, str]) -> str:
    return f"{key[0]} × {key[1]}" if isinstance(key, tuple) and len(key) == 2 else str(key)


def _format_cl_ylabel(ell_factor: int, units: str | None) -> str:
    prefix = _ELL_PREFIX[ell_factor]
    return rf"{prefix}\;[\mathrm{{{units}}}]$" if units else f"{prefix}$"


def _validate_channel_labels(labels: Any, expected: int, name: str = "channel_labels") -> list[str]:
    if isinstance(labels, (str, bytes)) or not isinstance(labels, Sequence):
        raise ValueError(f"{name} must be a sequence of {expected} strings, got {type(labels).__name__}.")
    if len(labels) != expected:
        raise ValueError(f"{name} length {len(labels)} != expected {expected}.")
    return [str(lbl) for lbl in labels]


def _resolve_channel_curves(
    spec: AngularPowerSpectrum,
    arr: np.ndarray,
    channels: int | tuple[int, int] | Sequence[int | tuple[int, int]] | None,
    channel_labels: Sequence[str] | tuple[Sequence[str], Sequence[str]] | None,
) -> list[tuple[str, np.ndarray]]:
    """Extract validated ``(suffix_label, 1d_curve)`` entries from a 1D/2D/3D array."""
    n_ell = int(spec.ell.shape[0])
    if arr.shape[-1] != n_ell:
        raise ValueError(f"Spectrum trailing length {arr.shape[-1]} != len(ell)={n_ell}.")

    if arr.ndim == 1:
        if channels is not None:
            raise ValueError("channels cannot be specified for a 1D AngularPowerSpectrum.")
        return [("", arr)]

    if arr.ndim == 2:
        n_ch = int(arr.shape[0])
        lbls = (
            _validate_channel_labels(channel_labels, n_ch)
            if channel_labels is not None
            else [f"ch {i}" for i in range(n_ch)]
        )
        if channels is None:
            idxs = list(range(n_ch))
        elif _is_int_index(channels):
            idxs = [int(channels)]
        elif isinstance(channels, Sequence) and not isinstance(channels, (str, bytes)):
            if len(channels) == 0:
                raise ValueError("channels must not be empty.")
            idxs = []
            for ch in channels:
                if not _is_int_index(ch):
                    raise ValueError(f"Expected integer channel index, got {ch!r}.")
                idxs.append(int(ch))
        else:
            raise ValueError(f"Invalid channels selector {channels!r} for 2D spectrum.")
        curves: list[tuple[str, np.ndarray]] = []
        for i in idxs:
            if not (0 <= i < n_ch):
                raise IndexError(f"Channel index {i} out of range for n_channels={n_ch}.")
            curves.append((lbls[i], arr[i]))
        return curves

    if arr.ndim == 3:
        n_a, n_b = int(arr.shape[0]), int(arr.shape[1])
        if channel_labels is None:
            la_list = [f"ch {i}" for i in range(n_a)]
            lb_list = [f"ch {j}" for j in range(n_b)]
        elif (
            isinstance(channel_labels, tuple)
            and len(channel_labels) == 2
            and not isinstance(channel_labels[0], str)
            and not isinstance(channel_labels[1], str)
        ):
            la_list = _validate_channel_labels(channel_labels[0], n_a, "channel_labels[0]")
            lb_list = _validate_channel_labels(channel_labels[1], n_b, "channel_labels[1]")
        else:
            if n_a != n_b:
                raise ValueError(
                    f"Asymmetric 3D spectrum ({n_a}, {n_b}) requires channel_labels=(labels_a, labels_b)."
                )
            shared = _validate_channel_labels(channel_labels, n_a)
            la_list, lb_list = shared, shared

        if channels is None:
            pairs = [(i, j) for i in range(n_a) for j in range(i if spec.is_auto else 0, n_b)]
        elif isinstance(channels, tuple) and len(channels) == 2 and all(_is_int_index(x) for x in channels):
            pairs = [(int(channels[0]), int(channels[1]))]
        elif isinstance(channels, Sequence) and not isinstance(channels, (str, bytes)):
            if len(channels) == 0:
                raise ValueError("channels must not be empty.")
            pairs = []
            for p in channels:
                if not isinstance(p, tuple) or len(p) != 2 or not all(_is_int_index(x) for x in p):
                    raise ValueError(f"Expected (i, j) channel tuple, got {p!r}.")
                pairs.append((int(p[0]), int(p[1])))
        else:
            raise ValueError(f"Invalid channels selector {channels!r} for 3D spectrum.")
        curves = []
        for i, j in pairs:
            if not (0 <= i < n_a and 0 <= j < n_b):
                raise IndexError(f"Channel pair {(i, j)} out of range for shape {(n_a, n_b)}.")
            curves.append((f"{la_list[i]}×{lb_list[j]}", arr[i, j]))
        return curves

    raise ValueError(f"Unsupported AngularPowerSpectrum array shape {arr.shape}.")


def _plot_curve_with_signed_logy(
    ax: Any,
    x: np.ndarray,
    y: np.ndarray,
    *,
    label: str | None,
    logy: bool,
    linestyle: str | None = None,
    **kwargs: Any,
) -> None:
    """Plot ``y(x)``, rendering negative points dashed as ``|y|`` when ``logy=True``."""
    kw = dict(kwargs)
    user_ls = kw.pop("linestyle", kw.pop("ls", None))
    eff_ls = linestyle if linestyle is not None else user_ls

    if not logy:
        if eff_ls is not None:
            kw["linestyle"] = eff_ls
        ax.plot(x, y, label=label, **kw)
        return

    finite = np.isfinite(y)
    has_pos = bool(np.any(finite & (y > 0.0)))
    has_neg = bool(np.any(finite & (y < 0.0)))
    if not has_neg:
        y_pos = np.where(finite & (y > 0.0), y, np.nan)
        if eff_ls is not None:
            kw["linestyle"] = eff_ls
        ax.plot(x, y_pos, label=label, **kw)
        return

    color = kw.pop("color", None)
    y_pos = np.where(finite & (y > 0.0), y, np.nan)
    y_neg = np.where(finite & (y < 0.0), np.abs(y), np.nan)
    if has_pos:
        (line,) = ax.plot(x, y_pos, label=label, color=color, linestyle=eff_ls or "-", **kw)
        neg_color = line.get_color()
        neg_label = f"{label} (-)" if label else None
    else:
        neg_color = color
        neg_label = f"{label} (-)" if label else "(-)"
    ax.plot(x, y_neg, label=neg_label, color=neg_color, linestyle="--", **kw)


def plot_windows(
    z: CosmologyGrid | ArrayLike,
    windows: Mapping[str, ArrayLike],
    *,
    normalize: bool = True,
    ax: Any | None = None,
    xlabel: str = r"Redshift $z$",
    ylabel: str | None = None,
    title: str | None = None,
    legend: bool = True,
    **plot_kwargs: Any,
) -> tuple[Any, Any]:
    """Plot Limber radial kernel functions ``W(z)``.

    Args:
        z: :class:`CosmologyGrid` (uses ``z.z``) or 1D redshift array ``(Nz,)``.
        windows: Non-empty mapping of ``{label: W(z)}`` where each kernel has
            shape ``(Nz,)`` or ``(Nch, Nz)``.
        normalize: If ``True`` (default), divide each curve by ``max(|W|)``
            (leaving all-zero curves unchanged) so mixed-unit kernels overlay.
        ax: Optional existing matplotlib ``Axes``.
        xlabel: x-axis label.
        ylabel: Optional y-axis label override.
        title: Optional axes title.
        legend: Whether to draw a legend.
        **plot_kwargs: Forwarded to ``ax.plot``.

    Returns:
        ``(fig, ax)`` tuple.
    """
    z_arr = _as_1d_float(z.z if isinstance(z, CosmologyGrid) else z, "z")
    if not isinstance(windows, Mapping) or len(windows) == 0:
        raise ValueError("windows must be a non-empty mapping of {label: W(z)}.")

    prepared: list[tuple[str, np.ndarray]] = []
    for label, raw in windows.items():
        w = np.asarray(raw, dtype=np.float64)
        if w.ndim == 1:
            if w.shape != z_arr.shape:
                raise ValueError(f"Window {label!r} shape {w.shape} does not match z shape {z_arr.shape}.")
            entries = [(str(label), w)]
        elif w.ndim == 2:
            if w.shape[1] != z_arr.shape[0]:
                raise ValueError(f"Window {label!r} trailing length {w.shape[1]} != len(z)={z_arr.shape[0]}.")
            entries = [(f"{label}[{i}]", w[i]) for i in range(w.shape[0])]
        else:
            raise ValueError(f"Window {label!r} must be 1D or 2D, got shape {w.shape}.")
        for name, curve in entries:
            y = curve
            if normalize:
                fin = np.isfinite(curve)
                peak = float(np.max(np.abs(curve[fin]))) if np.any(fin) else 0.0
                if peak > 0.0:
                    y = curve / peak
            prepared.append((name, y))

    fig, ax = _resolve_ax(ax)
    for name, y in prepared:
        ax.plot(z_arr, y, label=name, **plot_kwargs)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(
        ylabel
        if ylabel is not None
        else (r"Normalized kernel $W(z) / \max|W|$" if normalize else r"Radial kernel $W(z)$")
    )
    if title is not None:
        ax.set_title(title)
    if legend:
        ax.legend(frameon=False)
    return fig, ax


def plot_cls(
    spectra: AngularPowerSpectrum | Mapping[str | tuple[str, str], AngularPowerSpectrum],
    *,
    component: str = "cl_tot",
    show_components: bool = False,
    ell_factor: int = 0,
    channels: int | tuple[int, int] | Sequence[int | tuple[int, int]] | None = None,
    channel_labels: Sequence[str] | tuple[Sequence[str], Sequence[str]] | None = None,
    logx: bool = True,
    logy: bool = True,
    ax: Any | None = None,
    xlabel: str = r"Multipole $\ell$",
    ylabel: str | None = None,
    title: str | None = None,
    legend: bool = True,
    **plot_kwargs: Any,
) -> tuple[Any, Any]:
    """Plot angular power spectra ``C_XY(ell)``.

    Args:
        spectra: Single :class:`AngularPowerSpectrum` (1D ``(Nell,)``, 2D
            ``(Nch, Nell)``, or 3D ``(Na, Nb, Nell)``) or non-empty mapping
            (e.g., from :meth:`HaloModel.predict`). Units (``sr``, ``Jy``,
            ``MJy``, ``Jy^2/sr``, ``MJy^2/sr``) are auto-labeled when uniform.
        component: One of ``("cl_tot", "cl_clust", "cl_1h", "cl_2h", "cl_shot")``.
        show_components: If ``True``, overlay ``cl_tot``, ``cl_2h``, ``cl_1h``,
            and non-zero ``cl_shot`` (requires single spectrum and single channel).
        ell_factor: Multipole scaling power ``0`` (``C_ell``), ``1``
            (``ell C_ell``), or ``2`` (``ell(ell+1) C_ell / (2 pi)``).
        channels: Optional channel index, ``(i, j)`` tuple, or non-empty sequence.
        channel_labels: Optional channel labels (or ``(labels_a, labels_b)`` for
            asymmetric 3D spectra).
        logx: Use log-scaled x-axis (default ``True``).
        logy: Use log-scaled y-axis (default ``True``); negative points are
            rendered dashed as ``|y|`` with a ``"(-)"`` label suffix.
        ax: Optional existing matplotlib ``Axes``.
        xlabel: x-axis label.
        ylabel: Optional y-axis label override.
        title: Optional axes title.
        legend: Whether to draw a legend.
        **plot_kwargs: Forwarded to ``ax.plot`` (explicit component linestyles
            override ``linestyle``/``ls`` when ``show_components=True``).

    Returns:
        ``(fig, ax)`` tuple.
    """
    if component not in _VALID_COMPONENTS:
        raise ValueError(f"component must be one of {_VALID_COMPONENTS}, got {component!r}.")
    if isinstance(ell_factor, bool) or ell_factor not in (0, 1, 2):
        raise ValueError(f"ell_factor must be 0, 1, or 2, got {ell_factor!r}.")

    is_single = isinstance(spectra, AngularPowerSpectrum)
    if is_single:
        spec_items: list[tuple[str | tuple[str, str], AngularPowerSpectrum]] = [
            ((spectra.tracer_a, spectra.tracer_b), spectra)
        ]
    elif isinstance(spectra, Mapping) and len(spectra) > 0:
        spec_items = list(spectra.items())
        for key, sp in spec_items:
            if not isinstance(sp, AngularPowerSpectrum):
                raise TypeError(f"spectra[{key!r}] must be an AngularPowerSpectrum, got {type(sp).__name__}.")
    else:
        raise TypeError("spectra must be an AngularPowerSpectrum or a non-empty Mapping of them.")

    if show_components and not is_single:
        raise ValueError("show_components=True requires a single AngularPowerSpectrum.")

    # Pre-validate and materialize all curves before creating any matplotlib figure.
    unit_set: set[str] = set()
    to_plot: list[tuple[np.ndarray, np.ndarray, str, str | None]] = []
    for key, spec in spec_items:
        unit_set.add(spec.units)
        ell = _as_1d_float(spec.ell, "spec.ell")
        pref = np.ones_like(ell) if ell_factor == 0 else (ell if ell_factor == 1 else ell * (ell + 1.0) / (2.0 * np.pi))
        base_label = _format_pair_label(key)
        curves = _resolve_channel_curves(spec, np.asarray(getattr(spec, component), dtype=np.float64), channels, channel_labels)
        if show_components:
            if len(curves) != 1:
                raise ValueError(f"show_components=True requires a single resolved channel (got {len(curves)}); pass channels=...")
            ch_lbl = curves[0][0]
            for comp_name, comp_label, ls in _COMPONENT_STYLE:
                comp_curve = _resolve_channel_curves(spec, np.asarray(getattr(spec, comp_name), dtype=np.float64), channels, channel_labels)[0][1]
                if comp_name == "cl_shot" and not np.any(comp_curve != 0.0):
                    continue
                lbl = f"{comp_label} ({ch_lbl})" if ch_lbl else comp_label
                to_plot.append((ell, pref * comp_curve, lbl, ls))
        else:
            for ch_lbl, curve in curves:
                lbl = f"{base_label} [{ch_lbl}]" if ch_lbl else base_label
                to_plot.append((ell, pref * curve, lbl, None))

    fig, ax = _resolve_ax(ax)
    pkw = dict(plot_kwargs)
    user_ls = pkw.pop("linestyle", pkw.pop("ls", None))
    for ell, y, lbl, ls in to_plot:
        _plot_curve_with_signed_logy(
            ax, ell, y, label=lbl, logy=logy, linestyle=ls if ls is not None else user_ls, **pkw
        )
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    common_units = next(iter(unit_set)) if len(unit_set) == 1 else None
    ax.set_ylabel(ylabel if ylabel is not None else _format_cl_ylabel(ell_factor, common_units))
    if title is not None:
        ax.set_title(title)
    if legend:
        ax.legend(frameon=False)
    return fig, ax


def plot_profiles(
    k: CosmologyGrid | ArrayLike,
    profiles: Mapping[str, ArrayLike],
    *,
    logx: bool = True,
    logy: bool = False,
    ax: Any | None = None,
    xlabel: str | None = None,
    ylabel: str = r"$u(k \mid M_h, z)$",
    title: str | None = None,
    legend: bool = True,
    **plot_kwargs: Any,
) -> tuple[Any, Any]:
    """Plot Fourier-space halo profiles ``u(k | M_h, z)`` or 3D ``P(k)`` slices.

    Args:
        k: :class:`CosmologyGrid` (uses ``k.k`` and auto-selects ``cMpc^-1`` vs
            ``h cMpc^-1`` label) or 1D wavenumber array ``(Nk,)``.
        profiles: Non-empty mapping of ``{label: array(Nk,)}``.
        logx: Use log-scaled x-axis (default ``True``).
        logy: Use log-scaled y-axis (default ``False``).
        ax: Optional existing matplotlib ``Axes``.
        xlabel: Optional x-axis label override.
        ylabel: y-axis label.
        title: Optional axes title.
        legend: Whether to draw a legend.
        **plot_kwargs: Forwarded to ``ax.plot``.

    Returns:
        ``(fig, ax)`` tuple.
    """
    if isinstance(k, CosmologyGrid):
        k_arr = _as_1d_float(k.k, "k")
        auto_xl = r"$k\;[h\,\mathrm{cMpc}^{-1}]$" if k.use_little_h else r"$k\;[\mathrm{cMpc}^{-1}]$"
    else:
        k_arr = _as_1d_float(k, "k")
        auto_xl = r"$k\;[\mathrm{cMpc}^{-1}]$"
    if not isinstance(profiles, Mapping) or len(profiles) == 0:
        raise ValueError("profiles must be a non-empty mapping of {label: profile(k)}.")

    prepared: list[tuple[str, np.ndarray]] = []
    for label, raw in profiles.items():
        y = _as_1d_float(raw, f"profiles[{label!r}]")
        if y.shape != k_arr.shape:
            raise ValueError(f"Profile {label!r} shape {y.shape} does not match k shape {k_arr.shape}.")
        prepared.append((str(label), y))

    fig, ax = _resolve_ax(ax)
    for label, y in prepared:
        ax.plot(k_arr, y, label=label, **plot_kwargs)
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel if xlabel is not None else auto_xl)
    ax.set_ylabel(ylabel)
    if title is not None:
        ax.set_title(title)
    if legend:
        ax.legend(frameon=False)
    return fig, ax


def _resolve_param_index(param: str | int, param_names: tuple[str, ...]) -> int:
    if isinstance(param, str):
        if param not in param_names:
            raise KeyError(f"Unknown parameter {param!r}; available: {list(param_names)}.")
        return param_names.index(param)
    if not _is_int_index(param):
        raise TypeError(f"params entries must be str or int, got {param!r}.")
    idx = int(param)
    if not (0 <= idx < len(param_names)):
        raise IndexError(f"Parameter index {idx} out of range for {len(param_names)} params.")
    return idx


def _gaussian_2d_radius(n_sigma: float) -> float:
    """2D Gaussian contour radius ``sqrt(-2 ln erfc(n / sqrt(2)))`` (1.515, 2.486 for 1, 2)."""
    tail = math.erfc(n_sigma / math.sqrt(2.0))
    return float(n_sigma) if tail <= 0.0 else math.sqrt(-2.0 * math.log(tail))


def plot_fisher_ellipse(
    fisher_or_cov: FisherResult | FisherDiagnostics | ArrayLike,
    *,
    center: ArrayLike | None = None,
    params: tuple[str, str] | tuple[int, int] = (0, 1),
    nsigma: Sequence[float] = (1.0, 2.0),
    labels: tuple[str, str] | None = None,
    ax: Any | None = None,
    color: str | None = None,
    fill: bool = True,
    alpha: float = 0.25,
    label: str | None = None,
    **patch_kwargs: Any,
) -> tuple[Any, Any]:
    """Plot 2D marginalized Gaussian confidence ellipses from Fisher or covariance.

    Contours enclose the same probability as 1D ``n sigma`` intervals using
    radius ``sqrt(-2 ln erfc(n / sqrt(2)))`` (``1.515`` for ``1 sigma``,
    ``2.486`` for ``2 sigma``).

    Args:
        fisher_or_cov: :class:`FisherResult`, :class:`FisherDiagnostics`, or a
            symmetric PSD 2x2 covariance matrix.
        center: Fiducial center. Defaults to ``theta0`` for :class:`FisherResult`;
            required otherwise. For :class:`FisherResult` / :class:`FisherDiagnostics`,
            a vector of length ``len(param_names)`` is indexed by ``params``
            (even when ``len(param_names) == 2``), while a 2-element vector for
            ``Np > 2`` is interpreted in ``params`` order.
        params: Distinct 2-tuple of parameter names or integer indices.
        nsigma: Non-empty sequence of finite positive sigma levels.
        labels: Optional ``(xlabel, ylabel)`` override.
        ax: Optional existing matplotlib ``Axes``.
        color: Optional ellipse/marker color (defaults to next cycle color).
        fill: Whether to fill ellipses (default ``True``).
        alpha: Fill opacity for inner contour (outer contour uses ``0.6 * alpha``).
        label: Optional legend label attached to the innermost ellipse.
        **patch_kwargs: Forwarded to ``matplotlib.patches.Ellipse`` (excluding
            ``facecolor``, ``edgecolor``, and ``alpha``).

    Returns:
        ``(fig, ax)`` tuple.
    """
    if not isinstance(params, tuple) or len(params) != 2:
        raise ValueError(f"params must be a 2-tuple of names or indices, got {params!r}.")
    if isinstance(nsigma, (str, bytes)) or not isinstance(nsigma, Sequence) or len(nsigma) == 0:
        raise ValueError("nsigma must be a non-empty sequence of positive floats.")
    ns_vals = [float(s) for s in nsigma]
    if any((not math.isfinite(s)) or s <= 0.0 for s in ns_vals):
        raise ValueError(f"nsigma entries must be finite and > 0, got {ns_vals}.")

    if isinstance(fisher_or_cov, (FisherResult, FisherDiagnostics)):
        diag = fisher_diagnostics(fisher_or_cov) if isinstance(fisher_or_cov, FisherResult) else fisher_or_cov
        ix = _resolve_param_index(params[0], diag.param_names)
        iy = _resolve_param_index(params[1], diag.param_names)
        if ix == iy:
            raise ValueError(f"params must refer to two distinct parameters, got {params!r}.")
        cov2 = np.asarray(diag.param_cov, dtype=np.float64)[np.ix_([ix, iy], [ix, iy])]
        if center is None:
            if not isinstance(fisher_or_cov, FisherResult):
                raise ValueError("center is required when passing FisherDiagnostics.")
            c_src = fisher_or_cov.theta0
        else:
            c_src = center
        c_arr = _as_1d_float(c_src, "center")
        c2 = c_arr[[ix, iy]] if c_arr.size == len(diag.param_names) else c_arr
        default_labels = (diag.param_names[ix], diag.param_names[iy])
    else:
        if center is None:
            raise ValueError("center is required when passing a raw 2x2 covariance matrix.")
        cov2 = np.asarray(fisher_or_cov, dtype=np.float64)
        if cov2.shape != (2, 2):
            raise ValueError(f"Raw covariance must have shape (2, 2), got {cov2.shape}.")
        c2 = _as_1d_float(center, "center")
        default_labels = None

    if c2.shape != (2,) or not np.all(np.isfinite(c2)):
        raise ValueError(f"Resolved center must be a finite 2-element vector, got {c2}.")
    if not np.all(np.isfinite(cov2)):
        raise ValueError("2x2 covariance must contain only finite entries.")
    sym_scale = float(np.max(np.abs(cov2)))
    if sym_scale > 0.0 and not np.allclose(cov2, cov2.T, rtol=1e-8, atol=1e-12 * sym_scale):
        raise ValueError("2x2 covariance must be symmetric.")
    cov2_sym = 0.5 * (cov2 + cov2.T)
    evals, evecs = np.linalg.eigh(cov2_sym)
    ev_scale = float(np.max(np.abs(evals)))
    if ev_scale > 0.0 and np.any(evals < -1e-10 * ev_scale):
        raise ValueError(f"2x2 covariance must be positive semidefinite; eigenvalues={evals}.")
    evals = np.maximum(evals, 0.0)
    angle_deg = math.degrees(math.atan2(float(evecs[1, 1]), float(evecs[0, 1])))

    _require_pyplot()
    from matplotlib.patches import Ellipse

    fig, ax = _resolve_ax(ax, figsize=(5.2, 4.6))
    (center_line,) = ax.plot(float(c2[0]), float(c2[1]), marker="+", color=color, markersize=7)
    base_color = center_line.get_color()
    pkw = dict(patch_kwargs)
    for reserved in ("facecolor", "edgecolor", "alpha"):
        pkw.pop(reserved, None)

    for idx, ns in enumerate(sorted(ns_vals, reverse=True)):
        r_scale = _gaussian_2d_radius(ns)
        face_alpha = alpha * (0.6 if (fill and len(ns_vals) > 1 and idx == 0) else 1.0)
        ell_patch = Ellipse(
            xy=(float(c2[0]), float(c2[1])),
            width=2.0 * r_scale * math.sqrt(float(evals[1])),
            height=2.0 * r_scale * math.sqrt(float(evals[0])),
            angle=angle_deg,
            facecolor=base_color if fill else "none",
            edgecolor=base_color,
            alpha=face_alpha if fill else 1.0,
            label=label if idx == len(ns_vals) - 1 else None,
            **pkw,
        )
        ax.add_patch(ell_patch)

    ax.autoscale_view()
    eff_labels = labels if labels is not None else default_labels
    if eff_labels is not None:
        ax.set_xlabel(eff_labels[0])
        ax.set_ylabel(eff_labels[1])
    if label is not None:
        ax.legend(frameon=False)
    return fig, ax
