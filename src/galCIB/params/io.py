"""Safe YAML and JSON configuration serialization helpers."""

from collections.abc import Mapping
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def _to_plain(obj: Any) -> Any:
    """Recursively convert JAX/NumPy scalars, arrays, and tuples to plain Python types."""
    if isinstance(obj, Mapping):
        return {str(k): _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.generic,)):
        return obj.item()
    if hasattr(obj, "tolist") and hasattr(obj, "shape"):
        # Handles both numpy.ndarray and jax.Array cleanly without importing jax here.
        if obj.shape == ():
            return obj.item()
        return obj.tolist()
    return obj


def save_config(config: Mapping[str, Any], path: str | Path) -> Path:
    """Serialize a configuration mapping to YAML (``.yaml``/``.yml``) or ``.json``.

    Args:
        config: Mapping of model/analysis configuration values.
        path: Destination path whose suffix determines the format.

    Returns:
        Resolved :class:`pathlib.Path` written to disk.

    Raises:
        ValueError: If ``path`` does not have a ``.yaml``, ``.yml``, or ``.json``
            extension.
    """
    dest = Path(path)
    suffix = dest.suffix.lower()
    if suffix not in {".yaml", ".yml", ".json"}:
        raise ValueError(
            f"Unsupported config format '{suffix}'. Expected '.yaml', '.yml', or '.json'."
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    plain = _to_plain(config)

    if suffix == ".json":
        with dest.open("w", encoding="utf-8") as fh:
            json.dump(plain, fh, indent=2)
            fh.write("\n")
    else:
        with dest.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(plain, fh, sort_keys=False)
    return dest.resolve()


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML (``.yaml``/``.yml``) or ``.json`` configuration file safely.

    Uses ``yaml.safe_load`` for YAML files to prevent arbitrary object execution.

    Args:
        path: Path to the configuration file.

    Returns:
        Top-level configuration dictionary.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the extension is unsupported or the root document is not
            a mapping.
    """
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Config file not found: {src}")
    suffix = src.suffix.lower()
    if suffix not in {".yaml", ".yml", ".json"}:
        raise ValueError(
            f"Unsupported config format '{suffix}'. Expected '.yaml', '.yml', or '.json'."
        )

    with src.open("r", encoding="utf-8") as fh:
        data = json.load(fh) if suffix == ".json" else yaml.safe_load(fh)

    if not isinstance(data, dict):
        raise ValueError(
            f"Expected a top-level mapping in '{src}', got {type(data).__name__}."
        )
    return data
