# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

"""Registry and loader for ahead-of-time compiled FlashQLA TVM-FFI binaries.

When built with precompiled kernels, the wheel ships ``executable.so`` binaries
and a ``manifest.json`` under ``flash_qla/precompiled/``. On a manifest hit,
calls to wrapped ``@tilelang.jit`` kernel factories load the shared library
directly via ``tilelang.tvm.runtime.load_module`` (~1 ms, no TIR elaboration or
``nvcc``); misses fall back transparently to TileLang's JIT compiler.

Set ``FLASH_QLA_DISABLE_PRECOMPILED=1`` to bypass the precompiled binaries and
always use TileLang JIT. Set ``FLASH_QLA_PRECOMPILED_ONLY=1`` to never JIT (no
``nvcc`` needed): a miss raises, naming the kernel and its arguments.
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import json
import os
import threading
from typing import Any

import torch
import tilelang

PRECOMPILED_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "precompiled")
MANIFEST_PATH = os.path.join(PRECOMPILED_DIR, "manifest.json")
MANIFEST_VERSION = 1

_LOAD_LOCK = threading.Lock()
_LOADED_MODULES: dict[str, Any] = {}
_WRAPPERS: list[PrecompiledKernel] = []


def _flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def is_disabled() -> bool:
    return _flag("FLASH_QLA_DISABLE_PRECOMPILED")


def is_precompiled_only() -> bool:
    return _flag("FLASH_QLA_PRECOMPILED_ONLY")


@functools.lru_cache(maxsize=1)
def _load_manifest() -> dict[str, Any] | None:
    if not os.path.isfile(MANIFEST_PATH):
        return None
    try:
        with open(MANIFEST_PATH, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("version") != MANIFEST_VERSION:
        return None
    return data


def clear_caches() -> None:
    """Clear in-memory manifest and loaded-module caches (for tests)."""
    _load_manifest.cache_clear()
    with _LOAD_LOCK:
        _LOADED_MODULES.clear()
        for wrapper in _WRAPPERS:
            with wrapper._lock:
                wrapper._fast_cache.clear()


def current_target_arch(device: Any = None) -> str:
    """Return the active CUDA target SM arch token (e.g. ``'sm_90a'``)."""
    from tvm.target import Target

    target = Target.current(allow_none=True)
    if target is not None and "arch" in target.attrs:
        return str(target.attrs["arch"])
    if not torch.cuda.is_available():
        raise ValueError(
            "No CUDA target active and no CUDA GPU detected."
        )
    dev = torch.cuda.current_device() if device is None else device
    cap = torch.cuda.get_device_capability(dev)
    return f"sm_{tilelang.contrib.nvcc.get_target_arch(cap)}"


def _canonical_value(value: Any) -> Any:
    if isinstance(value, torch.dtype):
        return str(value).removeprefix("torch.")
    if isinstance(value, bool):
        return value
    if value is None or isinstance(value, (int, float, str)):
        return value
    raise TypeError(f"Unsupported precompile key argument type: {type(value)!r}")


def kernel_key(arch: str, name: str, arguments: dict[str, Any]) -> str | None:
    """Compute the manifest SHA-256 key for a kernel specialization."""
    try:
        canonical = {k: _canonical_value(v) for k, v in arguments.items()}
    except TypeError:
        return None
    payload = json.dumps(
        {"arch": arch, "name": name, "args": canonical},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_precompiled(key: str) -> Any | None:
    """Load a precompiled TVM-FFI executable module by manifest key, or None."""
    mod = _LOADED_MODULES.get(key)
    if mod is not None:
        return mod

    manifest = _load_manifest()
    if manifest is None:
        return None
    rel_path = manifest.get("kernels", {}).get(key)
    if not rel_path:
        return None
    so_path = os.path.join(PRECOMPILED_DIR, rel_path)
    if not os.path.isfile(so_path):
        return None

    with _LOAD_LOCK:
        mod = _LOADED_MODULES.get(key)
        if mod is None:
            from tvm import runtime

            mod = runtime.load_module(so_path)
            _LOADED_MODULES[key] = mod
        return mod


class PrecompiledKernel:
    """Drop-in wrapper around a lazy ``@tilelang.jit`` kernel factory."""

    def __init__(self, name: str, jit_fn: Any):
        self.name = name
        self.jit = jit_fn
        self._sig = inspect.signature(jit_fn.func.orig_func)
        self._lock = threading.Lock()
        self._fast_cache: dict[tuple[Any, ...], Any] = {}
        with _LOAD_LOCK:
            _WRAPPERS.append(self)

    def canonical_key(self, arch: str, *args: Any, **kwargs: Any) -> str:
        bound = self._sig.bind(*args, **kwargs)
        bound.apply_defaults()
        key = kernel_key(arch, self.name, dict(bound.arguments))
        if key is None:
            raise TypeError(
                f"Cannot compute precompile key for {self.name} with {bound.arguments!r}"
            )
        return key

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if not is_disabled() and _load_manifest() is not None:
            arch = current_target_arch()
            fast_key = (arch, args, tuple(kwargs.items()))
            try:
                cached = self._fast_cache.get(fast_key)
            except TypeError:
                fast_key = None
                cached = None
            if cached is not None:
                return cached

            bound = self._sig.bind(*args, **kwargs)
            bound.apply_defaults()
            key = kernel_key(arch, self.name, dict(bound.arguments))
            if key is not None:
                mod = load_precompiled(key)
                if mod is not None:
                    if fast_key is not None:
                        with self._lock:
                            self._fast_cache[fast_key] = mod
                    return mod

        if is_precompiled_only():
            bound = self._sig.bind(*args, **kwargs)
            bound.apply_defaults()
            raise RuntimeError(
                f"FlashQLA kernel {self.name} is not precompiled for "
                f"{current_target_arch()} with {dict(bound.arguments)!r}, and "
                "FLASH_QLA_PRECOMPILED_ONLY allows no compiling"
            )
        return self.jit(*args, **kwargs)

    def __getattr__(self, item: str) -> Any:
        return getattr(self.jit, item)


def precompiled(name: str):
    """Decorator placed directly above ``@tilelang.jit``."""

    def decorator(jit_fn: Any) -> PrecompiledKernel:
        return PrecompiledKernel(name, jit_fn)

    return decorator


def precompiled_archs() -> tuple[str, ...]:
    """Return all SM target archs present in the packaged manifest."""
    if is_disabled():
        return ()
    manifest = _load_manifest()
    if manifest is None:
        return ()
    return tuple(sorted(manifest.get("configs", {}).keys()))


def precompiled_configs(
    arch: str | None = None,
    device: Any = None,
) -> tuple[tuple[int, int, int], ...]:
    """Return precompiled ``(num_qk_heads, num_v_heads, head_dim)`` tuples for ``arch``."""
    if is_disabled():
        return ()
    manifest = _load_manifest()
    if manifest is None:
        return ()
    if arch is None:
        try:
            arch = current_target_arch(device=device)
        except (RuntimeError, ValueError):
            return ()
    raw = manifest.get("configs", {}).get(arch, [])
    return tuple(tuple(int(x) for x in cfg) for cfg in raw)


def has_precompiled(
    *,
    num_qk_heads: int,
    num_v_heads: int,
    head_dim: int = 128,
    arch: str | None = None,
    device: Any = None,
) -> bool:
    """Whether precompiled kernels are bundled for the given head config and SM arch."""
    if is_disabled():
        return False
    manifest = _load_manifest()
    if manifest is None:
        return False
    if arch is None:
        try:
            arch = current_target_arch(device=device)
        except (RuntimeError, ValueError):
            return False
    target_cfg = [int(num_qk_heads), int(num_v_heads), int(head_dim)]
    return target_cfg in manifest.get("configs", {}).get(arch, [])
