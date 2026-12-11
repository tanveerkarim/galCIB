"""Self-describing parameter and model specifications for named-dict interfaces."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import jax.numpy as jnp
from jax import Array


@dataclass(frozen=True)
class ParamSpec:
    """Metadata and validation specification for a single scalar model parameter.

    Attributes:
        name: Unique parameter identifier (e.g., ``"log10Mpeak"``).
        default: Fiducial/default numeric value.
        bounds: Optional ``(low, high)`` inclusive prior/physical bounds.
        units: Human-readable physical units (e.g., ``"Msun"``, ``"K"``, ``""``).
        description: Concise physical description of the parameter.
        fixed: If ``True``, held fixed at ``default`` by default during sampling.
    """

    name: str
    default: float
    bounds: tuple[float, float] | None = None
    units: str = ""
    description: str = ""
    fixed: bool = False

    def __post_init__(self) -> None:
        if not self.name or not isinstance(self.name, str):
            raise ValueError("ParamSpec.name must be a non-empty string.")
        if not math.isfinite(float(self.default)):
            raise ValueError(
                f"ParamSpec '{self.name}' default must be finite, got {self.default}."
            )
        if self.bounds is not None:
            if len(self.bounds) != 2:
                raise ValueError(
                    f"ParamSpec '{self.name}' bounds must be a (low, high) 2-tuple."
                )
            lo, hi = float(self.bounds[0]), float(self.bounds[1])
            if not (math.isfinite(lo) and math.isfinite(hi)) or lo >= hi:
                raise ValueError(
                    f"ParamSpec '{self.name}' bounds must satisfy finite low < high, "
                    f"got ({lo}, {hi})."
                )
            if not (lo <= float(self.default) <= hi):
                raise ValueError(
                    f"ParamSpec '{self.name}' default {self.default} lies outside "
                    f"bounds ({lo}, {hi})."
                )
            object.__setattr__(self, "bounds", (lo, hi))

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain JSON/YAML-safe dictionary."""
        return {
            "name": self.name,
            "default": float(self.default),
            "bounds": list(self.bounds) if self.bounds is not None else None,
            "units": self.units,
            "description": self.description,
            "fixed": bool(self.fixed),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ParamSpec":
        """Reconstruct a :class:`ParamSpec` from a dictionary."""
        name = data["name"]
        if not isinstance(name, str):
            raise ValueError(
                f"ParamSpec.name must be a string, got {type(name).__name__}."
            )
        bounds = data.get("bounds")
        parsed_bounds = tuple(float(v) for v in bounds) if bounds is not None else None
        return cls(
            name=name,
            default=float(data["default"]),
            bounds=parsed_bounds,  # type: ignore[arg-type]
            units=str(data.get("units", "")),
            description=str(data.get("description", "")),
            fixed=bool(data.get("fixed", False)),
        )


@dataclass(frozen=True)
class ModelSpec:
    """Ordered, self-describing collection of :class:`ParamSpec` entries.

    Provides named-dictionary validation, defaults lookup, and pure-JAX
    flat-vector <-> named-dict conversion for HMC/NUTS samplers.

    Attributes:
        name: Model identifier (e.g., ``"M21"``, ``"Y23"``, ``"DESI-ELG"``).
        params: Ordered tuple of :class:`ParamSpec` entries.
        description: Concise description of the physical model.
    """

    name: str
    params: tuple[ParamSpec, ...]
    description: str = ""

    def __post_init__(self) -> None:
        if not self.name or not isinstance(self.name, str):
            raise ValueError("ModelSpec.name must be a non-empty string.")
        params_tuple = tuple(self.params)
        seen: set[str] = set()
        for p in params_tuple:
            if not isinstance(p, ParamSpec):
                raise TypeError(f"Expected ParamSpec, got {type(p).__name__}.")
            if p.name in seen:
                raise ValueError(
                    f"Duplicate parameter '{p.name}' in ModelSpec '{self.name}'."
                )
            seen.add(p.name)
        object.__setattr__(self, "params", params_tuple)

    @property
    def required_params(self) -> tuple[str, ...]:
        """Ordered tuple of all parameter names required by this model."""
        return tuple(p.name for p in self.params)

    @property
    def free_params(self) -> tuple[str, ...]:
        """Ordered tuple of non-fixed (free) parameter names."""
        return tuple(p.name for p in self.params if not p.fixed)

    @property
    def fixed_params(self) -> tuple[str, ...]:
        """Ordered tuple of fixed parameter names."""
        return tuple(p.name for p in self.params if p.fixed)

    @property
    def param_map(self) -> dict[str, ParamSpec]:
        """Mapping from parameter name to :class:`ParamSpec`."""
        return {p.name: p for p in self.params}

    def defaults(self) -> dict[str, float]:
        """Return a fresh dict of default parameter values."""
        return {p.name: float(p.default) for p in self.params}

    def bounds_dict(
        self, include_fixed: bool = False
    ) -> dict[str, tuple[float, float]]:
        """Return ``{name: (low, high)}`` for parameters with defined bounds."""
        out: dict[str, tuple[float, float]] = {}
        for p in self.params:
            if (include_fixed or not p.fixed) and p.bounds is not None:
                out[p.name] = p.bounds
        return out

    def validate(
        self,
        values: Mapping[str, Any],
        *,
        check_bounds: bool = True,
        allow_missing: bool = False,
        allow_extra: bool = False,
    ) -> dict[str, Any]:
        """Validate a concrete named parameter dict and return a new copy.

        Does not mutate ``values``. If ``allow_missing=True``, missing keys are
        populated from :meth:`defaults`.

        Raises:
            KeyError: If required keys are missing (when ``allow_missing=False``)
                or unknown keys are present (when ``allow_extra=False``).
            ValueError: If any parameter is non-finite or outside its bounds.
        """
        pmap = self.param_map
        keys = set(values.keys())
        req = set(pmap.keys())

        extra = sorted(keys - req)
        if extra and not allow_extra:
            raise KeyError(
                f"Unknown parameter(s) for model '{self.name}': {extra}. "
                f"Expected subset of {list(self.required_params)}."
            )

        missing = sorted(req - keys)
        if missing and not allow_missing:
            raise KeyError(
                f"Missing required parameter(s) for model '{self.name}': {missing}."
            )

        result: dict[str, Any] = {}
        for name, spec in pmap.items():
            val = values[name] if name in values else spec.default
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError(
                    f"Parameter '{name}' for model '{self.name}' must be finite, "
                    f"got {val}."
                )
            if check_bounds and spec.bounds is not None:
                lo, hi = spec.bounds
                if not (lo <= fval <= hi):
                    raise ValueError(
                        f"Parameter '{name}'={fval} outside bounds ({lo}, {hi}) "
                        f"for model '{self.name}'."
                    )
            result[name] = val

        if allow_extra:
            for k in extra:
                result[k] = values[k]
        return result

    def to_vector(
        self,
        values: Mapping[str, Any],
        names: Sequence[str] | None = None,
    ) -> Array:
        """Pack named parameter dict into a 1D JAX ``float64`` vector.

        Pure JAX and ``jax.jit``/``jax.grad``-compatible.

        Args:
            values: Mapping containing at least every key in ``names``.
            names: Parameter order to pack. Defaults to :attr:`free_params`.

        Returns:
            1D JAX ``float64`` array of shape ``(len(names),)``.
        """
        order = tuple(self.free_params if names is None else names)
        if len(set(order)) != len(order):
            raise ValueError(
                f"Duplicate parameter name(s) in vector order for '{self.name}': {order}"
            )
        unknown = [k for k in order if k not in self.param_map]
        if unknown:
            raise KeyError(
                f"Unknown parameter name(s) in vector order for '{self.name}': {unknown}"
            )
        missing = [k for k in order if k not in values]
        if missing:
            raise KeyError(
                f"Missing parameter(s) in values dict for '{self.name}': {missing}"
            )
        if not order:
            return jnp.empty((0,), dtype=jnp.float64)
        scalars: list[Array] = []
        for k in order:
            v = jnp.asarray(values[k], dtype=jnp.float64)
            if v.ndim != 0:
                raise ValueError(
                    f"Parameter '{k}' for '{self.name}' must be scalar (), "
                    f"got shape {v.shape}."
                )
            scalars.append(v)
        return jnp.stack(scalars)

    def from_vector(
        self,
        vector: Array,
        names: Sequence[str] | None = None,
        base: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Unpack a 1D JAX vector into a complete named parameter dictionary.

        Pure JAX and ``jax.jit``/``jax.grad``-compatible. Fixed or omitted
        parameters are filled from ``base`` (or :meth:`defaults` if ``base`` is
        ``None``).

        Args:
            vector: 1D array of shape ``(len(names),)``.
            names: Ordered parameter names corresponding to entries of ``vector``.
                Defaults to :attr:`free_params`.
            base: Optional base parameter dict to override (defaults to
                :meth:`defaults`).

        Returns:
            Fresh dict mapping every parameter name in :attr:`required_params`
            to its value (JAX scalar for unpacked entries).
        """
        order = tuple(self.free_params if names is None else names)
        if len(set(order)) != len(order):
            raise ValueError(
                f"Duplicate parameter name(s) in vector order for '{self.name}': {order}"
            )
        unknown = [k for k in order if k not in self.param_map]
        if unknown:
            raise KeyError(
                f"Unknown parameter name(s) in vector order for '{self.name}': {unknown}"
            )
        vec = jnp.asarray(vector, dtype=jnp.float64)
        if vec.ndim != 1 or vec.shape[0] != len(order):
            raise ValueError(
                f"Expected 1D vector of length {len(order)} for '{self.name}', "
                f"got shape {vec.shape}."
            )
        out: dict[str, Any] = self.defaults()
        if base is not None:
            out.update(base)
        for i, k in enumerate(order):
            out[k] = vec[i]
        return out

    def to_dict(self) -> dict[str, Any]:
        """Serialize model schema to a plain JSON/YAML-safe dictionary."""
        return {
            "name": self.name,
            "description": self.description,
            "params": [p.to_dict() for p in self.params],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ModelSpec":
        """Reconstruct a :class:`ModelSpec` from a dictionary."""
        return cls(
            name=str(data["name"]),
            description=str(data.get("description", "")),
            params=tuple(ParamSpec.from_dict(p) for p in data["params"]),
        )
