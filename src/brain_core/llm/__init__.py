"""One interface, several backends. Everything downstream talks to `LLM`."""
from __future__ import annotations

import threading

from .base import LLM, DeviceBusy, FakeLLM, GuardedLLM

__all__ = ["LLM", "DeviceBusy", "FakeLLM", "GuardedLLM", "get_llm", "close_all"]

# One device, one resident model, one lock: every consumer in this process shares them.
_DEVICE_LOCK = threading.Lock()
_REGISTRY: dict[tuple, GuardedLLM] = {}
_REGISTRY_LOCK = threading.Lock()


def get_llm(name: str, cfg) -> GuardedLLM:
    """Return the shared, lock-guarded backend for `name`. enrich and ask share the Hailo one."""
    key = (name, str(cfg.hailo_hef) if name == "hailo" else "")
    with _REGISTRY_LOCK:
        if key in _REGISTRY:
            return _REGISTRY[key]
        match name:
            case "fake":
                guarded = GuardedLLM(FakeLLM())
            case "hailo":
                from .hailo import HailoLLM

                guarded = GuardedLLM(HailoLLM(cfg.hailo_hef), _DEVICE_LOCK)
            case "cpu" | "cloud":
                raise NotImplementedError(f"backend {name!r} is not implemented yet")
            case other:
                raise ValueError(f"unknown backend {other!r}")
        _REGISTRY[key] = guarded
        return guarded


def close_all() -> None:
    with _REGISTRY_LOCK:
        for llm in _REGISTRY.values():
            llm.close()
        _REGISTRY.clear()
