"""Generic self-describing model registry shared across tracers and physics modules."""

from collections.abc import Callable
from typing import Generic, TypeVar

from .spec import ModelSpec

T = TypeVar("T", bound=Callable)


class ModelRegistry(Generic[T]):
    """Registry pairing named model callables/factories with their :class:`ModelSpec`.

    Enables self-describing discovery across HODs, SFRs, SEDs, halo profiles,
    and future gas-profile tracers (tSZ, kSZ):
    ``registry.get_spec("M21").required_params``.
    """

    def __init__(self, category: str) -> None:
        self.category = category
        self._models: dict[str, tuple[T, ModelSpec]] = {}

    def register(
        self,
        name: str,
        model: T,
        spec: ModelSpec,
        *,
        overwrite: bool = False,
    ) -> T:
        """Register ``model`` with its :class:`ModelSpec` under ``name``."""
        if not name or not isinstance(name, str):
            raise ValueError("Model name must be a non-empty string.")
        if not isinstance(spec, ModelSpec):
            raise TypeError(f"Expected ModelSpec, got {type(spec).__name__}.")
        if name in self._models and not overwrite:
            raise ValueError(
                f"{self.category} model '{name}' is already registered. "
                "Pass overwrite=True to replace it."
            )
        self._models[name] = (model, spec)
        return model

    def get(self, name: str) -> T:
        """Return the registered callable/factory for ``name``."""
        if name not in self._models:
            raise KeyError(
                f"Unknown {self.category} model '{name}'. "
                f"Available: {self.list_models()}."
            )
        return self._models[name][0]

    def get_spec(self, name: str) -> ModelSpec:
        """Return the :class:`ModelSpec` for ``name``."""
        if name not in self._models:
            raise KeyError(
                f"Unknown {self.category} model '{name}'. "
                f"Available: {self.list_models()}."
            )
        return self._models[name][1]

    def required_params(self, name: str) -> tuple[str, ...]:
        """Return ordered required parameter names for ``name``."""
        return self.get_spec(name).required_params

    def list_models(self) -> list[str]:
        """Return sorted list of registered model names."""
        return sorted(self._models.keys())

    def __contains__(self, name: object) -> bool:
        return name in self._models

    def __len__(self) -> int:
        return len(self._models)
