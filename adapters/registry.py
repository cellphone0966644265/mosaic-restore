"""Adapter registry / plugin system.

Third-party projection or stereo formats can register themselves by calling
``register_adapter("my-format", MyAdapter)``.  Existing names are protected
unless ``replace=True`` is explicitly passed.
"""
from __future__ import annotations

from typing import Callable

from .base import AdapterError, SphericalAdapter
from .eqr180_sbs import EQR180SBSAdapter
from .eqr360_mono import EQR360MonoAdapter

_FACTORIES: dict[str, Callable[[], SphericalAdapter]] = {}
_ALIASES: dict[str, str] = {}


def register_adapter(name: str, factory: Callable[[], SphericalAdapter], *, replace: bool = False) -> None:
    key = name.strip().lower()
    if not key:
        raise AdapterError("adapter name must not be empty")
    if key in _FACTORIES and not replace:
        raise AdapterError(f"adapter already registered: {name}")
    _FACTORIES[key] = factory
    _ALIASES[key] = key
    try:
        inst = factory()
        for alias in getattr(inst.spec, "aliases", ()):
            _ALIASES[alias.strip().lower()] = key
    except Exception:
        pass


def register_instance(adapter: SphericalAdapter, *, replace: bool = False) -> None:
    register_adapter(adapter.name, lambda: adapter, replace=replace)


def list_adapters() -> list[str]:
    return sorted(k for k, v in _FACTORIES.items() if _ALIASES.get(k) == k)


def get_adapter(name: str) -> SphericalAdapter:
    key = name.strip().lower()
    canonical = _ALIASES.get(key, key)
    if canonical not in _FACTORIES:
        raise AdapterError(
            f"Unknown format {name!r}. Available: {', '.join(list_adapters())}"
        )
    return _FACTORIES[canonical]()


def default_adapter() -> SphericalAdapter:
    return EQR180SBSAdapter()


def _bootstrap() -> None:
    register_adapter("180-sbs-eqr", EQR180SBSAdapter, replace=True)
    register_adapter("360-mono-eqr", EQR360MonoAdapter, replace=True)


_bootstrap()
