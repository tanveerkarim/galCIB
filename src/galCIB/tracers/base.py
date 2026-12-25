"""Generalized pure-JAX scalar-field ``Tracer`` protocol and halo contractions.

Defines the immutable :class:`TracerHaloKernel` pytree, the runtime-checkable
:class:`Tracer` protocol (covering discrete Galaxy/CIB tracers, continuous
halo-profile tracers such as halo-model matter and future tSZ/kSZ gas profiles,
and CAMB Halofit/HMCode ``nonlinear_field`` matter tracers), and uniform
vectorized 1-halo / 2-halo mass-integral helpers consumed by downstream
``powerspectra`` builders.
"""

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import jax
import jax.numpy as jnp
from jax import Array

from ..cosmology.grid import CosmologyGrid
from ..halo.structure import HaloStructure
from ..numerics.config import enable_x64

enable_x64()

VALID_TRACER_KINDS: tuple[str, ...] = ("discrete", "continuous", "nonlinear_field")


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class TracerHaloKernel:
    """Factored JAX pytree encapsulating a tracer's 1-halo and 2-halo weights.

    Avoids materializing 5D ``(Nch, Nch, Nk, NMh, Nz)`` tensors during
    reverse-mode automatic differentiation.

    Attributes:
        kind: Static kernel kind, one of:

            - ``"discrete"``: central/satellite split (Galaxy, CIB).
            - ``"continuous"``: single continuous Fourier halo profile
              (halo-model matter, future tSZ/kSZ).
            - ``"nonlinear_field"``: directly supplied nonlinear total-matter
              power spectrum ``P_mm^nl(k, z)`` (CAMB Halofit/HMCode).
        w_cen: Normalized central halo weight ``(Nch, NMh, Nz)`` (discrete).
        w_sat: Normalized satellite halo weight ``(Nch, NMh, Nz)`` (discrete).
        u_sat: Satellite Fourier profile ``u(k, M_h, z)`` ``(Nk, NMh, Nz)`` (discrete).
        w_cs_1h: Optional normalized central–satellite pair weight
            ``<N_c N_s> / norm^2`` ``(Nch, NMh, Nz)`` (single-channel discrete,
            exact under ``strict_conformity=True`` or ``False``).
        w_ss_1h: Optional normalized satellite–satellite pair weight
            ``<N_s(N_s - 1)> / norm^2`` ``(Nch, NMh, Nz)`` (single-channel discrete).
        u_cont: Continuous Fourier halo weight ``(Nch, Nk, NMh, Nz)`` (continuous).
        i2h_counterterm: Optional unresolved low-mass 2-halo bias counterterm
            ``(Nch, Nz)`` (continuous; restores ``I_m(k -> 0, z) = 1``).
        pk_nl: Nonlinear total-matter power spectrum ``P_mm^nl(k, z)``
            ``(Nk, Nz)`` (``nonlinear_field``).
        structure_use_cb: Optional build-time ``HaloStructure.use_cb`` convention
            (static aux metadata) validated by :func:`tracer_two_halo_integral`
            to catch mismatched halo-bias structures.
    """

    kind: str
    w_cen: Array | None = None
    w_sat: Array | None = None
    u_sat: Array | None = None
    w_cs_1h: Array | None = None
    w_ss_1h: Array | None = None
    u_cont: Array | None = None
    i2h_counterterm: Array | None = None
    pk_nl: Array | None = None
    structure_use_cb: bool | None = None

    def __post_init__(self) -> None:
        if self.kind not in VALID_TRACER_KINDS:
            raise ValueError(
                f"TracerHaloKernel.kind must be one of {VALID_TRACER_KINDS}, "
                f"got {self.kind!r}."
            )
        if self.structure_use_cb is not None and not isinstance(
            self.structure_use_cb, bool
        ):
            raise TypeError(
                "structure_use_cb must be a bool or None, "
                f"got {self.structure_use_cb!r}."
            )
        if self.kind == "discrete":
            if self.w_cen is None or self.w_sat is None or self.u_sat is None:
                raise ValueError(
                    "Discrete TracerHaloKernel requires w_cen, w_sat, and u_sat."
                )
            if self.u_cont is not None or self.i2h_counterterm is not None or self.pk_nl is not None:
                raise ValueError(
                    "Discrete TracerHaloKernel cannot set u_cont, i2h_counterterm, or pk_nl."
                )
            if self.w_cen.ndim != 3 or self.w_sat.shape != self.w_cen.shape:
                raise ValueError(
                    f"Discrete w_cen and w_sat must be 3D (Nch, NMh, Nz) with matching "
                    f"shapes; got {self.w_cen.shape} and {self.w_sat.shape}."
                )
            n_ch, n_mh, n_z = self.w_cen.shape
            if self.u_sat.ndim != 3 or self.u_sat.shape[1:] != (n_mh, n_z):
                raise ValueError(
                    f"Discrete u_sat must have shape (Nk, {n_mh}, {n_z}), "
                    f"got {self.u_sat.shape}."
                )
            if (self.w_cs_1h is None) != (self.w_ss_1h is None):
                raise ValueError(
                    "w_cs_1h and w_ss_1h must either both be provided or both be None."
                )
            if self.w_cs_1h is not None and self.w_ss_1h is not None:
                if n_ch != 1:
                    raise ValueError(
                        "Explicit 1-halo pair weights (w_cs_1h, w_ss_1h) are only "
                        f"supported for single-channel (Nch=1) tracers, got Nch={n_ch}."
                    )
                if (
                    self.w_cs_1h.shape != self.w_cen.shape
                    or self.w_ss_1h.shape != self.w_cen.shape
                ):
                    raise ValueError(
                        f"w_cs_1h and w_ss_1h must match w_cen shape {self.w_cen.shape}; "
                        f"got {self.w_cs_1h.shape} and {self.w_ss_1h.shape}."
                    )
        elif self.kind == "continuous":
            if self.u_cont is None:
                raise ValueError("Continuous TracerHaloKernel requires u_cont.")
            if (
                self.w_cen is not None
                or self.w_sat is not None
                or self.u_sat is not None
                or self.w_cs_1h is not None
                or self.w_ss_1h is not None
                or self.pk_nl is not None
            ):
                raise ValueError(
                    "Continuous TracerHaloKernel cannot set discrete or pk_nl fields."
                )
            if self.u_cont.ndim != 4:
                raise ValueError(
                    f"Continuous u_cont must be 4D (Nch, Nk, NMh, Nz), "
                    f"got shape {self.u_cont.shape}."
                )
            n_ch, _, _, n_z = self.u_cont.shape
            if self.i2h_counterterm is not None and self.i2h_counterterm.shape != (n_ch, n_z):
                raise ValueError(
                    f"i2h_counterterm must have shape ({n_ch}, {n_z}), "
                    f"got {self.i2h_counterterm.shape}."
                )
        else:  # nonlinear_field
            if self.pk_nl is None:
                raise ValueError("nonlinear_field TracerHaloKernel requires pk_nl.")
            if (
                self.w_cen is not None
                or self.w_sat is not None
                or self.u_sat is not None
                or self.w_cs_1h is not None
                or self.w_ss_1h is not None
                or self.u_cont is not None
                or self.i2h_counterterm is not None
            ):
                raise ValueError(
                    "nonlinear_field TracerHaloKernel only accepts pk_nl."
                )
            if self.pk_nl.ndim != 2:
                raise ValueError(
                    f"nonlinear_field pk_nl must be 2D (Nk, Nz), got shape {self.pk_nl.shape}."
                )

    @property
    def n_channels(self) -> int:
        """Number of leading tracer channels ``Nch``."""
        if self.kind == "discrete":
            assert self.w_cen is not None
            return int(self.w_cen.shape[-3])
        if self.kind == "continuous":
            assert self.u_cont is not None
            return int(self.u_cont.shape[-4])
        return 1

    def tree_flatten(
        self,
    ) -> tuple[tuple[Array | None, ...], tuple[str, bool | None]]:
        children = (
            self.w_cen,
            self.w_sat,
            self.u_sat,
            self.w_cs_1h,
            self.w_ss_1h,
            self.u_cont,
            self.i2h_counterterm,
            self.pk_nl,
        )
        return children, (self.kind, self.structure_use_cb)

    @classmethod
    def tree_unflatten(
        cls,
        aux: tuple[str, bool | None],
        children: tuple[Array | None, ...],
    ) -> "TracerHaloKernel":
        # Bypass __post_init__ so JAX sentinel/eval_shape/vmap transforms succeed.
        obj = object.__new__(cls)
        object.__setattr__(obj, "kind", aux[0])
        object.__setattr__(obj, "structure_use_cb", aux[1])
        object.__setattr__(obj, "w_cen", children[0])
        object.__setattr__(obj, "w_sat", children[1])
        object.__setattr__(obj, "u_sat", children[2])
        object.__setattr__(obj, "w_cs_1h", children[3])
        object.__setattr__(obj, "w_ss_1h", children[4])
        object.__setattr__(obj, "u_cont", children[5])
        object.__setattr__(obj, "i2h_counterterm", children[6])
        object.__setattr__(obj, "pk_nl", children[7])
        return obj


@runtime_checkable
class Tracer(Protocol):
    """Structural protocol satisfied by all pure-JAX scalar-field tracers."""

    @property
    def name(self) -> str: ...

    @property
    def kind(self) -> str: ...

    @property
    def use_cb(self) -> bool: ...

    @property
    def use_little_h(self) -> bool: ...

    @property
    def n_channels(self) -> int: ...

    @property
    def is_multichannel(self) -> bool: ...

    @property
    def W(self) -> Array: ...

    @property
    def W_2d(self) -> Array: ...

    @property
    def halo_kernel(self) -> TracerHaloKernel: ...

    @property
    def color_correction(self) -> Array | None: ...

    @property
    def color_correct_shot_noise(self) -> bool: ...

    @property
    def shot_noise(self) -> Array | None: ...


def _validate_tracer_grid(grid: CosmologyGrid, tracer: Tracer) -> TracerHaloKernel:
    """Validate unit-basis and grid-shape compatibility between ``grid`` and ``tracer``."""
    if tracer.use_little_h != grid.use_little_h:
        raise ValueError(
            f"Unit-basis mismatch: tracer {tracer.name!r} has "
            f"use_little_h={tracer.use_little_h}, but grid has "
            f"use_little_h={grid.use_little_h}."
        )
    kernel = tracer.halo_kernel
    expected_mz = (grid.NMh, grid.Nz)
    expected_kmz = (grid.Nk, grid.NMh, grid.Nz)
    if kernel.kind == "discrete":
        assert kernel.w_cen is not None and kernel.u_sat is not None
        if kernel.w_cen.shape[1:] != expected_mz:
            raise ValueError(
                f"Tracer {tracer.name!r} w_cen/w_sat (NMh, Nz)={kernel.w_cen.shape[1:]} "
                f"does not match grid {expected_mz}."
            )
        if kernel.u_sat.shape != expected_kmz:
            raise ValueError(
                f"Tracer {tracer.name!r} u_sat shape {kernel.u_sat.shape} "
                f"does not match grid {expected_kmz}."
            )
    elif kernel.kind == "continuous":
        assert kernel.u_cont is not None
        if kernel.u_cont.shape[1:] != expected_kmz:
            raise ValueError(
                f"Tracer {tracer.name!r} u_cont (Nk, NMh, Nz)={kernel.u_cont.shape[1:]} "
                f"does not match grid {expected_kmz}."
            )
    else:
        assert kernel.pk_nl is not None
        if kernel.pk_nl.shape != (grid.Nk, grid.Nz):
            raise ValueError(
                f"Tracer {tracer.name!r} pk_nl shape {kernel.pk_nl.shape} "
                f"does not match grid {(grid.Nk, grid.Nz)}."
            )
    return kernel


def tracer_two_halo_integral(
    grid: CosmologyGrid,
    structure: HaloStructure,
    tracer: Tracer,
) -> Array:
    """Compute the 2-halo bias integral ``I_X(a, k, z)`` of shape ``(Nch, Nk, Nz)``.

    .. math::

        I_X(a, k, z) = A_X(a, z) + \\int \\frac{d^2 N}{d\\log_{10}M_h\\,dV}\\,
        b_h(M_h, z)\\, U_X(a, k, M_h, z)\\, d\\log_{10}M_h

    Here ``a`` indexes the tracer channel (``0`` for single-channel tracers,
    ``0..Nnu-1`` for CIB frequencies). ``A_X`` is ``0`` for discrete tracers and
    equals the unresolved low-mass bias counterterm for ``halo_model`` matter.

    Raises ``ValueError`` for ``nonlinear_field`` (``matter_model="halofit"``)
    tracers, which carry ``P_mm^nl(k, z)`` directly in
    ``tracer.halo_kernel.pk_nl`` rather than a 2-halo mass integral (use
    ``matter_model="halo_model"`` for 1h+2h halo integrals). Callers must pass
    the same :class:`HaloStructure` instance used to construct ``tracer`` — in
    particular for ``halo_model`` continuous matter tracers whose unresolved
    low-mass counterterm ``i2h_counterterm`` depends on ``structure.b_h``. Only
    ``structure.use_cb`` is validated automatically so JAX compilation stays
    independent of dynamic ``b_h`` values. Guards non-finite
    inputs/intermediates with ``stop_gradient`` + double-``jnp.where`` so
    invalid slices return ``NaN`` without leaking VJP cotangents into valid
    siblings.
    """
    kernel = _validate_tracer_grid(grid, tracer)
    if kernel.kind == "nonlinear_field":
        raise ValueError(
            f"tracer_two_halo_integral is undefined for nonlinear_field tracer "
            f"{tracer.name!r} (matter_model='halofit'). Consume "
            f"tracer.halo_kernel.pk_nl directly (or construct with "
            f"matter_model='halo_model' for 1h+2h halo-model integrals)."
        )

    if structure.b_h.shape != (grid.NMh, grid.Nz):
        raise ValueError(
            f"HaloStructure.b_h shape {structure.b_h.shape} does not match "
            f"grid (NMh, Nz)={(grid.NMh, grid.Nz)}."
        )
    if kernel.structure_use_cb is not None and structure.use_cb != kernel.structure_use_cb:
        raise ValueError(
            f"HaloStructure.use_cb={structure.use_cb} does not match tracer "
            f"{tracer.name!r} build-time halo structure convention "
            f"(structure_use_cb={kernel.structure_use_cb})."
        )

    hmf = jnp.asarray(grid.hmf_grid, dtype=jnp.float64)
    bh = jnp.asarray(structure.b_h, dtype=jnp.float64)
    wm = jnp.asarray(grid.w_log10Mh, dtype=jnp.float64)

    bad_hmf = ~jnp.isfinite(jax.lax.stop_gradient(hmf))
    bad_bh = ~jnp.isfinite(jax.lax.stop_gradient(bh))
    bad_wm = ~jnp.isfinite(jax.lax.stop_gradient(wm))
    bad_mz = bad_hmf | bad_bh
    safe_hmf = jnp.where(bad_mz, 0.0, hmf)
    safe_bh = jnp.where(bad_mz, 0.0, bh)
    safe_wm = jnp.where(bad_wm, 0.0, wm)
    hmf_b = safe_hmf * safe_bh
    bad_mz = bad_mz | (~jnp.isfinite(jax.lax.stop_gradient(hmf_b)))
    safe_hmf_b = jnp.where(bad_mz, 0.0, hmf_b)
    hmf_b_wm = safe_hmf_b * safe_wm[:, None]
    bad_mz = bad_mz | (~jnp.isfinite(jax.lax.stop_gradient(hmf_b_wm)))
    safe_hmf_b_wm = jnp.where(bad_mz, 0.0, hmf_b_wm)
    bad_z = jnp.any(bad_mz, axis=0) | jnp.any(bad_wm)  # (Nz,)

    if kernel.kind == "discrete":
        assert kernel.w_cen is not None and kernel.w_sat is not None and kernel.u_sat is not None
        wc = jnp.asarray(kernel.w_cen, dtype=jnp.float64)
        ws = jnp.asarray(kernel.w_sat, dtype=jnp.float64)
        us = jnp.asarray(kernel.u_sat, dtype=jnp.float64)

        bad_wc = ~jnp.isfinite(jax.lax.stop_gradient(wc))
        bad_ws = ~jnp.isfinite(jax.lax.stop_gradient(ws))
        bad_us = ~jnp.isfinite(jax.lax.stop_gradient(us))
        safe_wc = jnp.where(bad_wc, 0.0, wc)
        safe_ws = jnp.where(bad_ws, 0.0, ws)
        safe_us = jnp.where(bad_us, 0.0, us)

        i_cen = jnp.einsum("mz,cmz->cz", safe_hmf_b_wm, safe_wc)  # (Nch, Nz)
        hbwm_u = safe_hmf_b_wm[None, :, :] * safe_us  # (Nk, NMh, Nz)
        bad_hbu = ~jnp.isfinite(jax.lax.stop_gradient(hbwm_u))
        safe_hbu = jnp.where(bad_hbu, 0.0, hbwm_u)
        i_sat = jnp.einsum("kmz,cmz->ckz", safe_hbu, safe_ws)  # (Nch, Nk, Nz)
        out = i_cen[:, None, :] + i_sat

        bad_out = (
            jnp.any(bad_wc | bad_ws, axis=1)[:, None, :]
            | jnp.any(bad_us | bad_hbu, axis=1)[None, :, :]
            | bad_z[None, None, :]
            | (~jnp.isfinite(jax.lax.stop_gradient(out)))
        )
        return jnp.where(bad_out, jnp.nan, out)

    # continuous
    assert kernel.u_cont is not None
    uc = jnp.asarray(kernel.u_cont, dtype=jnp.float64)
    bad_uc = ~jnp.isfinite(jax.lax.stop_gradient(uc))
    safe_uc = jnp.where(bad_uc, 0.0, uc)
    out = jnp.einsum("mz,ckmz->ckz", safe_hmf_b_wm, safe_uc)
    bad_ct = jnp.zeros((uc.shape[0], 1, grid.Nz), dtype=bool)
    if kernel.i2h_counterterm is not None:
        ct = jnp.asarray(kernel.i2h_counterterm, dtype=jnp.float64)
        bad_ct = (~jnp.isfinite(jax.lax.stop_gradient(ct)))[:, None, :]
        safe_ct = jnp.where(bad_ct[:, 0, :], 0.0, ct)
        out = out + safe_ct[:, None, :]

    bad_out = (
        jnp.any(bad_uc, axis=2)
        | bad_ct
        | bad_z[None, None, :]
        | (~jnp.isfinite(jax.lax.stop_gradient(out)))
    )
    return jnp.where(bad_out, jnp.nan, out)


def tracer_one_halo_auto_power(
    grid: CosmologyGrid,
    tracer: Tracer,
) -> Array:
    """Compute the 1-halo auto/channel-cross spectrum ``P^{1h}_{XX}(a, b, k, z)``.

    Shape is ``(Nch, Nch, Nk, Nz)`` in ``cMpc^3`` (``use_little_h=False``) or
    ``(cMpc / h)^3`` (``use_little_h=True``):

    - Discrete with explicit pair weights (``GalaxyTracer``, ``Nch=1``):
      uses ``2 * w_cs_1h * u_sat + w_ss_1h * u_sat^2`` (exact under both
      ``strict_conformity=True`` and ``False``; excludes central–central self-pairs).
    - Discrete without explicit pair weights (``CIBTracer``):
      uses ``(w_c,a w_s,b + w_c,b w_s,a) u_sat + w_s,a w_s,b u_sat^2`` via
      factored ``einsum`` contractions (zero 5D allocation; excludes central–central
      self-pairs).
    - Continuous (halo-model matter, future tSZ/kSZ):
      uses ``u_cont,a * u_cont,b``.
    - ``nonlinear_field``: raises ``ValueError`` (consume
      ``tracer.halo_kernel.pk_nl`` directly, or use
      ``matter_model="halo_model"`` for 1h+2h halo-model integrals).
    """
    kernel = _validate_tracer_grid(grid, tracer)
    if kernel.kind == "nonlinear_field":
        raise ValueError(
            f"tracer_one_halo_auto_power is undefined for nonlinear_field tracer "
            f"{tracer.name!r} (matter_model='halofit'). Consume "
            f"tracer.halo_kernel.pk_nl directly (or construct with "
            f"matter_model='halo_model' for 1h+2h halo-model integrals)."
        )

    hmf = jnp.asarray(grid.hmf_grid, dtype=jnp.float64)
    wm = jnp.asarray(grid.w_log10Mh, dtype=jnp.float64)
    bad_hmf = ~jnp.isfinite(jax.lax.stop_gradient(hmf))
    bad_wm = ~jnp.isfinite(jax.lax.stop_gradient(wm))
    safe_hmf = jnp.where(bad_hmf, 0.0, hmf)
    safe_wm = jnp.where(bad_wm, 0.0, wm)
    hmf_wm = safe_hmf * safe_wm[:, None]
    bad_mz = bad_hmf | (~jnp.isfinite(jax.lax.stop_gradient(hmf_wm)))
    safe_hmf_wm = jnp.where(bad_mz, 0.0, hmf_wm)
    bad_z = jnp.any(bad_mz, axis=0) | jnp.any(bad_wm)  # (Nz,)

    if kernel.kind == "discrete":
        assert kernel.w_cen is not None and kernel.w_sat is not None and kernel.u_sat is not None
        us = jnp.asarray(kernel.u_sat, dtype=jnp.float64)
        bad_us = ~jnp.isfinite(jax.lax.stop_gradient(us))
        safe_us = jnp.where(bad_us, 0.0, us)
        a_u = safe_hmf_wm[None, :, :] * safe_us  # (Nk, NMh, Nz)
        bad_au = ~jnp.isfinite(jax.lax.stop_gradient(a_u))
        safe_au = jnp.where(bad_au, 0.0, a_u)
        a_u2 = safe_au * safe_us
        bad_au2 = ~jnp.isfinite(jax.lax.stop_gradient(a_u2))
        safe_au2 = jnp.where(bad_au2, 0.0, a_u2)
        bad_kz = jnp.any(bad_us | bad_au | bad_au2, axis=1)  # (Nk, Nz)

        if kernel.w_cs_1h is not None and kernel.w_ss_1h is not None:
            wcs = jnp.asarray(kernel.w_cs_1h, dtype=jnp.float64)
            wss = jnp.asarray(kernel.w_ss_1h, dtype=jnp.float64)
            bad_wcs = ~jnp.isfinite(jax.lax.stop_gradient(wcs))
            bad_wss = ~jnp.isfinite(jax.lax.stop_gradient(wss))
            safe_wcs = jnp.where(bad_wcs, 0.0, wcs)
            safe_wss = jnp.where(bad_wss, 0.0, wss)
            cs_term = jnp.einsum("kmz,cmz->ckz", safe_au, safe_wcs)
            ss_term = jnp.einsum("kmz,cmz->ckz", safe_au2, safe_wss)
            out = (2.0 * cs_term + ss_term)[:, None, :, :]  # (1, 1, Nk, Nz)
            bad_out = (
                jnp.any(bad_wcs | bad_wss, axis=1)[:, None, None, :]
                | bad_kz[None, None, :, :]
                | bad_z[None, None, None, :]
                | (~jnp.isfinite(jax.lax.stop_gradient(out)))
            )
            return jnp.where(bad_out, jnp.nan, out)

        wc = jnp.asarray(kernel.w_cen, dtype=jnp.float64)
        ws = jnp.asarray(kernel.w_sat, dtype=jnp.float64)
        bad_wc = ~jnp.isfinite(jax.lax.stop_gradient(wc))
        bad_ws = ~jnp.isfinite(jax.lax.stop_gradient(ws))
        safe_wc = jnp.where(bad_wc, 0.0, wc)
        safe_ws = jnp.where(bad_ws, 0.0, ws)

        # Note: optimize=[(1, 2), (0, 1)] forms the 4D intermediate ws * a_u2
        # without intermediate overflow masking (safe physically since
        # |ws * a_u2| << 1.8e308 for all physical CIB emissivities).
        cs = jnp.einsum("amz,bmz,kmz->abkz", safe_wc, safe_ws, safe_au, optimize=[(1, 2), (0, 1)])
        ss = jnp.einsum("amz,bmz,kmz->abkz", safe_ws, safe_ws, safe_au2, optimize=[(1, 2), (0, 1)])
        out = cs + jnp.swapaxes(cs, 0, 1) + ss

        bad_cz = jnp.any(bad_wc | bad_ws, axis=1)  # (Nch, Nz)
        bad_out = (
            bad_cz[:, None, None, :]
            | bad_cz[None, :, None, :]
            | bad_kz[None, None, :, :]
            | bad_z[None, None, None, :]
            | (~jnp.isfinite(jax.lax.stop_gradient(out)))
        )
        return jnp.where(bad_out, jnp.nan, out)

    # continuous
    assert kernel.u_cont is not None
    uc = jnp.asarray(kernel.u_cont, dtype=jnp.float64)
    bad_uc = ~jnp.isfinite(jax.lax.stop_gradient(uc))
    safe_uc = jnp.where(bad_uc, 0.0, uc)
    hmf_uc = safe_hmf_wm[None, None, :, :] * safe_uc
    bad_huc = bad_uc | (~jnp.isfinite(jax.lax.stop_gradient(hmf_uc)))
    safe_huc = jnp.where(bad_huc, 0.0, hmf_uc)
    out = jnp.einsum("akmz,bkmz->abkz", safe_huc, safe_uc)
    bad_hckz = jnp.any(bad_huc, axis=2)  # (Nch, Nk, Nz)
    bad_ckz = jnp.any(bad_uc, axis=2)  # (Nch, Nk, Nz)
    bad_out = (
        bad_hckz[:, None, :, :]
        | bad_ckz[None, :, :, :]
        | bad_z[None, None, None, :]
        | (~jnp.isfinite(jax.lax.stop_gradient(out)))
    )
    return jnp.where(bad_out, jnp.nan, out)
