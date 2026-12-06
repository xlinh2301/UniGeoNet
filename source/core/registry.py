"""Lightweight component registry for config-driven architecture assembly."""

from __future__ import annotations

from typing import Any, Callable, Mapping, TypeVar

T = TypeVar("T")


class Registry:
    """Named mapping from string identifiers to classes or builder callables."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._items: dict[str, Callable[..., Any]] = {}

    def register(self, name: str | None = None) -> Callable[[T], T]:
        """Decorator registering a class or callable under ``name`` (or ``obj.__name__``)."""

        def _decorator(obj: T) -> T:
            key = name or getattr(obj, "__name__", None)
            if not key:
                raise ValueError(f"Cannot infer registry key for {obj!r} in {self.name}")
            if key in self._items:
                raise KeyError(
                    f"Duplicate registration '{key}' in registry '{self.name}'"
                )
            self._items[key] = obj  # type: ignore[assignment]
            return obj

        return _decorator

    def get(self, name: str) -> Callable[..., Any]:
        """Return registered constructor or raise a helpful KeyError."""
        if name not in self._items:
            available = ", ".join(sorted(self._items)) or "<empty>"
            raise KeyError(
                f"Unknown '{name}' in registry '{self.name}'. Available: {available}"
            )
        return self._items[name]

    def contains(self, name: str) -> bool:
        return name in self._items

    def list(self) -> list[str]:
        return sorted(self._items.keys())

    def __repr__(self) -> str:
        return f"Registry(name={self.name!r}, count={len(self._items)})"


def build_from_cfg(
    cfg: Mapping[str, Any] | Any,
    registry: Registry,
    **extra_kwargs: Any,
) -> Any:
    """Instantiate a registered component from a config dict or Pydantic model.

    Accepts either ``{"type": "...", "params": {...}}`` or flat ``{"type": "...", ...}``.
    """
    if hasattr(cfg, "model_dump"):
        raw = cfg.model_dump()
    elif isinstance(cfg, Mapping):
        raw = dict(cfg)
    else:
        raise TypeError(f"Expected mapping or config model, got {type(cfg).__name__}")

    if "type" not in raw or not raw["type"]:
        raise ValueError(f"Missing 'type' key in config for registry '{registry.name}'")

    comp_type = str(raw.pop("type"))
    params = raw.pop("params", None)
    if params is None:
        init_kwargs = raw
    elif isinstance(params, Mapping):
        if raw:
            raise ValueError(
                f"Unexpected extra keys alongside 'params' for '{comp_type}': {sorted(raw)}"
            )
        init_kwargs = dict(params)
    else:
        raise TypeError(f"'params' must be a mapping for '{comp_type}'")

    # Explicit extra_kwargs (e.g. inferred in_channels) override unset defaults cleanly.
    merged = {**init_kwargs, **extra_kwargs}
    cls_or_fn = registry.get(comp_type)
    return cls_or_fn(**merged)


BACKBONES = Registry("backbones")
NECKS = Registry("necks")
HEADS = Registry("heads")
MODELS = Registry("models")
LOSSES = Registry("losses")
DATASETS = Registry("datasets")
EVALUATORS = Registry("evaluators")
