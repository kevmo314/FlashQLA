#!/usr/bin/env python3
# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

"""Ahead-of-time compile FlashQLA kernels for multiple CUDA SM architectures
without requiring a GPU.

Exports TVM-FFI shared libraries (``executable.so``) and a ``manifest.json``
into ``flash_qla/precompiled/`` so the packaged wheel loads kernels directly at
runtime without invoking ``nvcc`` or TileLang's TIR compiler.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import itertools
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

ARCH_BACKENDS: dict[str, tuple[str, int]] = {
    "sm_90a": ("hopper", 64),
    "sm_100a": ("blackwell", 64),
    "sm_103a": ("blackwell", 64),
    "sm_120a": ("blackwell_sm120", 32),
    "sm_121a": ("blackwell_sm120", 32),
}

DEFAULT_ARCHS = ("sm_90a", "sm_100a", "sm_103a", "sm_120a")
DEFAULT_CONFIGS = (
    (16, 16, 128),
    (16, 32, 128),
    (16, 48, 128),
    (16, 64, 128),
)

_TORCH_DTYPE_KEYS = frozenset(
    {
        "qkva_dtype",
        "g_dtype",
        "b_dtype",
        "h0_dtype",
        "ht_dtype",
        "h_dtype",
        "o_dtype",
        "seqlen_dtype",
    }
)


def parse_config(text: str) -> tuple[int, int, int]:
    parts = [int(x.strip()) for x in text.split(",")]
    if len(parts) != 3 or any(p <= 0 for p in parts):
        raise argparse.ArgumentTypeError(
            f"Expected positive K_heads,V_heads,head_dim tuple, got {text!r}"
        )
    hk, hv, d = parts
    if hv % hk != 0:
        raise argparse.ArgumentTypeError(
            f"V_heads ({hv}) must be divisible by K_heads ({hk})"
        )
    if d != 128:
        raise argparse.ArgumentTypeError(
            f"FlashQLA requires head_dim == 128, got {d}"
        )
    return (hk, hv, d)


def parse_arch_config(text: str) -> tuple[str, tuple[int, int, int]]:
    arch, _, config = text.partition(":")
    if arch not in ARCH_BACKENDS:
        raise argparse.ArgumentTypeError(
            f"Expected ARCH:K_heads,V_heads,head_dim with ARCH one of "
            f"{sorted(ARCH_BACKENDS)}, got {text!r}"
        )
    return arch, parse_config(config)


def build_specs(
    arch: str,
    configs: list[tuple[int, int, int]],
    *,
    include_training: bool = True,
) -> list[dict[str, Any]]:
    """Build the complete list of kernel compile specs for one SM arch."""
    if arch not in ARCH_BACKENDS:
        raise ValueError(
            f"Unsupported arch {arch!r}; expected one of {sorted(ARCH_BACKENDS)}"
        )
    backend, chunk_size = ARCH_BACKENDS[arch]
    is_blackwell = backend == "blackwell"
    is_sm120 = backend == "blackwell_sm120"

    specs: list[dict[str, Any]] = []
    for hk, hv, d in configs:
        scale = d**-0.5

        # 1. Chunk-local gate cumsum (forward dense/varlen, plus backward reverse)
        cumsum_modes = [(False, False, False), (True, False, False)]
        if include_training:
            cumsum_modes.extend([(True, True, True), (False, True, True)])
        for is_varlen, reverse, zero_last in cumsum_modes:
            specs.append(
                {
                    "kernel": "utils.cumsum",
                    "args": [hv, chunk_size],
                    "kwargs": {
                        "accum_dtype": "float32",
                        "g_dtype": "float32",
                        "seqlen_dtype": "int32",
                        "is_varlen": is_varlen,
                        "reverse": reverse,
                        "zero_last_chunk": zero_last,
                    },
                }
            )

        # 2. KKT triangular inverse (dense + varlen)
        for is_varlen in (False, True):
            specs.append(
                {
                    "kernel": f"{backend}.kkt_solve",
                    "args": [hv, hk, d, chunk_size],
                    "kwargs": {
                        "accum_dtype": "float32",
                        "qkva_dtype": "bfloat16",
                        "b_dtype": "float32",
                        "seqlen_dtype": "int32",
                        "is_varlen": is_varlen,
                    },
                }
            )

        # 3. Fused chunk GDR forward (serving dense + packed varlen + training varlen)
        if backend == "hopper":
            # Max GH100 die has 144 SMs (TARGET_NUM_CTAS <= 100), so H_v >= 64
            # always has grid_size * 2 >= 128 > 100 and never picks block_DV=32.
            block_dvs = (32, 64, 128) if hv < 64 else (64, 128)
        elif is_blackwell:
            block_dvs = (64, 128)
        else:
            block_dvs = (64,)

        fwd_modes = [
            # (is_varlen, use_initial_state, store_final_state, shared_initial_state)
            (False, False, False, False),
            (False, False, True, False),
            (False, True, True, False),
            (False, True, False, False),
            (True, False, False, False),
            (True, True, False, True),
            (True, True, False, False),
        ]
        for is_varlen, use_init, store_final, shared_init in fwd_modes:
            if is_blackwell:
                if not is_varlen or (include_training and not use_init and not store_final):
                    inc_opts: tuple[bool | None, ...] = (False, True)
                else:
                    inc_opts = (False,)
            else:
                inc_opts = (None,)
            for bdv in block_dvs:
                for inc in inc_opts:
                    kw: dict[str, Any] = {
                        "accum_dtype": "float32",
                        "qkva_dtype": "bfloat16",
                        "g_dtype": "float32",
                        "b_dtype": "float32",
                        "h0_dtype": "float32",
                        "ht_dtype": "float32",
                        "h_dtype": "bfloat16",
                        "o_dtype": "bfloat16",
                        "seqlen_dtype": "int32",
                        "use_initial_state": use_init,
                        "store_final_state": store_final,
                        "store_h": False,
                        "store_o": True,
                        "is_varlen": is_varlen,
                        "is_cp": False,
                        "state_v_first": False,
                        "block_DV": bdv,
                        "shared_initial_state": shared_init,
                    }
                    if inc is not None:
                        kw["has_incomplete_tile"] = inc
                    specs.append(
                        {
                            "kernel": f"{backend}.fused_fwd",
                            "args": [hv, hk, d, d, chunk_size, scale],
                            "kwargs": kw,
                        }
                    )

        # 4. Training backward kernels
        if include_training:
            # A segment of a longer sequence starts from the state before it
            # (use_initial_state) and takes the gradient of the state it
            # returns (use_dht).
            for is_varlen, carried in itertools.product((True, False), (False, True)):
                inc_opts = (False, True) if is_blackwell else (None,)
                for inc in inc_opts:
                    kw = {
                        "accum_dtype": "float32",
                        "qkva_dtype": "bfloat16",
                        "g_dtype": "float32",
                        "b_dtype": "float32",
                        "h0_dtype": "float32",
                        "h_dtype": "bfloat16",
                        "seqlen_dtype": "int32",
                        "use_initial_state": carried,
                        "store_final_state": False,
                        "store_h": True,
                        "is_varlen": is_varlen,
                        "is_cp": False,
                        "state_v_first": False,
                    }
                    if is_sm120:
                        kw["ht_dtype"] = "float32"
                    if inc is not None:
                        kw["has_incomplete_tile"] = inc
                    specs.append(
                        {
                            "kernel": f"{backend}.prepare_h",
                            "args": [hv, hk, d, d, chunk_size],
                            "kwargs": kw,
                        }
                    )

                specs.append(
                    {
                        "kernel": f"{backend}.fused_bwd",
                        "args": [hv, hk, d, d, chunk_size, scale],
                        "kwargs": {
                            "accum_dtype": "float32",
                            "qkva_dtype": "bfloat16",
                            "g_dtype": "float32",
                            "b_dtype": "float32",
                            "h_dtype": "bfloat16",
                            "o_dtype": "bfloat16",
                            "seqlen_dtype": "int32",
                            "is_varlen": is_varlen,
                            "use_dht": carried,
                            "state_v_first": False,
                        },
                    }
                )

            if is_sm120:
                specs.append(
                    {
                        "kernel": "blackwell_sm120.zero_bwd_padding",
                        "args": [hv, d, d],
                        "kwargs": {
                            "qkva_dtype": "bfloat16",
                            "g_dtype": "float32",
                            "b_dtype": "float32",
                            "seqlen_dtype": "int32",
                        },
                    }
                )

            if hk < hv:
                specs.append(
                    {
                        "kernel": "utils.group_reduce",
                        "args": [hv, hk, d],
                        "kwargs": {
                            "accum_dtype": "float32",
                            "qkva_dtype": "bfloat16",
                        },
                    }
                )

    return specs


def _resolve_kernel_map(backend: str) -> dict[str, Any]:
    from flash_qla.ops.utils.cumsum import tilelang_chunk_local_cumsum
    from flash_qla.ops.utils.group_reduce import tilelang_group_reduce_vector

    kernels: dict[str, Any] = {
        "utils.cumsum": tilelang_chunk_local_cumsum,
        "utils.group_reduce": tilelang_group_reduce_vector,
    }
    if backend == "hopper":
        from flash_qla.ops.gated_delta_rule.chunk.hopper.fused_bwd import (
            tilelang_fused_chunk_gdr_bwd,
        )
        from flash_qla.ops.gated_delta_rule.chunk.hopper.fused_fwd import (
            tilelang_fused_chunk_gdr_fwd,
        )
        from flash_qla.ops.gated_delta_rule.chunk.hopper.kkt_solve import (
            tilelang_kkt_solve,
        )
        from flash_qla.ops.gated_delta_rule.chunk.hopper.prepare_h import (
            tilelang_prepare_h,
        )

        kernels.update(
            {
                "hopper.kkt_solve": tilelang_kkt_solve,
                "hopper.fused_fwd": tilelang_fused_chunk_gdr_fwd,
                "hopper.prepare_h": tilelang_prepare_h,
                "hopper.fused_bwd": tilelang_fused_chunk_gdr_bwd,
            }
        )
    elif backend == "blackwell":
        from flash_qla.ops.gated_delta_rule.chunk.blackwell.fused_bwd import (
            tilelang_fused_chunk_gdr_bwd,
        )
        from flash_qla.ops.gated_delta_rule.chunk.blackwell.fused_fwd import (
            tilelang_fused_chunk_gdr_fwd,
        )
        from flash_qla.ops.gated_delta_rule.chunk.blackwell.kkt_solve import (
            tilelang_kkt_solve,
        )
        from flash_qla.ops.gated_delta_rule.chunk.blackwell.prepare_h import (
            tilelang_prepare_h,
        )

        kernels.update(
            {
                "blackwell.kkt_solve": tilelang_kkt_solve,
                "blackwell.fused_fwd": tilelang_fused_chunk_gdr_fwd,
                "blackwell.prepare_h": tilelang_prepare_h,
                "blackwell.fused_bwd": tilelang_fused_chunk_gdr_bwd,
            }
        )
    elif backend == "blackwell_sm120":
        from flash_qla.ops.gated_delta_rule.chunk.blackwell_sm120.fused_bwd import (
            tilelang_fused_chunk_gdr_bwd,
            tilelang_zero_bwd_padding,
        )
        from flash_qla.ops.gated_delta_rule.chunk.blackwell_sm120.fused_fwd import (
            tilelang_fused_chunk_gdr_fwd,
        )
        from flash_qla.ops.gated_delta_rule.chunk.blackwell_sm120.kkt_solve import (
            tilelang_kkt_solve,
        )
        from flash_qla.ops.gated_delta_rule.chunk.blackwell_sm120.prepare_h import (
            tilelang_prepare_h,
        )

        kernels.update(
            {
                "blackwell_sm120.kkt_solve": tilelang_kkt_solve,
                "blackwell_sm120.fused_fwd": tilelang_fused_chunk_gdr_fwd,
                "blackwell_sm120.prepare_h": tilelang_prepare_h,
                "blackwell_sm120.fused_bwd": tilelang_fused_chunk_gdr_bwd,
                "blackwell_sm120.zero_bwd_padding": tilelang_zero_bwd_padding,
            }
        )
    else:
        raise ValueError(f"Unknown backend: {backend!r}")
    return kernels


def _hydrate_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    import torch

    out = dict(kwargs)
    for k in _TORCH_DTYPE_KEYS:
        v = out.get(k)
        if isinstance(v, str):
            out[k] = getattr(torch, v)
    return out


def _arch_to_cap(arch: str) -> tuple[int, int]:
    num = arch.removeprefix("sm_").rstrip("af")
    if len(num) == 2:
        return int(num[0]), int(num[1])
    if len(num) == 3:
        return int(num[:2]), int(num[2])
    raise ValueError(f"Cannot parse SM capability from {arch!r}")


def _run_compile_worker(arch: str, out_dir: str, specs_path: str) -> None:
    os.environ["FLASH_QLA_DISABLE_PRECOMPILED"] = "1"
    os.environ["TILELANG_DISABLE_CACHE"] = "1"
    os.environ.setdefault("TILELANG_PRINT_ON_COMPILATION", "0")

    import tilelang
    from tvm.target import Target

    with open(specs_path, encoding="utf-8") as f:
        specs: list[dict[str, Any]] = json.load(f)

    backend, _ = ARCH_BACKENDS[arch]
    kernels_dir = Path(out_dir) / "kernels"
    kernels_dir.mkdir(parents=True, exist_ok=True)

    target = Target({"kind": "cuda", "arch": arch})
    compiled: dict[str, str] = {}
    with target:
        import flash_qla  # noqa: F401  (initializes arch-selected chunk module)

        kernel_map = _resolve_kernel_map(backend)
        for spec in specs:
            wrapper = kernel_map[spec["kernel"]]
            args = spec["args"]
            kwargs = _hydrate_kwargs(spec["kwargs"])
            key = wrapper.canonical_key(arch, *args, **kwargs)
            rel_path = f"kernels/{key}.so"
            dest = Path(out_dir) / rel_path
            if dest.is_file():
                compiled[key] = rel_path
                continue
            jit_kernel = wrapper.jit.compile(*args, **kwargs)
            executable = jit_kernel.adapter.get_exportable_executable()
            tmp_so = kernels_dir / f".{key}.{os.getpid()}_{uuid.uuid4().hex[:8]}.tmp.so"
            try:
                executable.export_library(str(tmp_so))
                os.replace(tmp_so, dest)
            finally:
                if tmp_so.exists():
                    tmp_so.unlink(missing_ok=True)
            compiled[key] = rel_path

    meta = {
        "tilelang_version": tilelang.__version__,
        "cuda_version": ".".join(
            map(str, tilelang.contrib.nvcc.get_cuda_version())
        ),
        "kernels": compiled,
    }
    print("PRECOMPILE_RESULT:" + json.dumps(meta))


def _run_verify_worker(arch: str, out_dir: str, specs_path: str, configs_json: str) -> None:
    os.environ.pop("FLASH_QLA_DISABLE_PRECOMPILED", None)
    os.environ["TILELANG_DISABLE_CACHE"] = "1"
    os.environ.setdefault("TILELANG_PRINT_ON_COMPILATION", "0")

    import torch
    import tilelang
    from tilelang.jit.kernel import JITKernel
    from tvm.target import Target

    # Fail loudly if any kernel misses the precompiled manifest and tries to JIT.
    def _forbid_jit(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError(f"Precompiled cache MISS on {arch}: attempted TileLang JIT")

    JITKernel.__init__ = _forbid_jit  # type: ignore[method-assign]

    cap = _arch_to_cap(arch)
    torch.cuda.is_available = lambda: True  # type: ignore[assignment]
    torch.cuda.current_device = lambda: 0  # type: ignore[assignment]
    torch.cuda.get_device_capability = lambda *_a, **_kw: cap  # type: ignore[assignment]

    with open(specs_path, encoding="utf-8") as f:
        specs: list[dict[str, Any]] = json.load(f)
    configs = [tuple(int(x) for x in c) for c in json.loads(configs_json)]
    backend, _ = ARCH_BACKENDS[arch]

    # Point flash_qla.precompiled at out_dir (supports verifying before install).
    with Target({"kind": "cuda", "arch": arch}):
        import flash_qla
        import flash_qla.precompiled as precompiled_mod

        precompiled_mod.PRECOMPILED_DIR = os.path.abspath(out_dir)
        precompiled_mod.MANIFEST_PATH = os.path.join(
            precompiled_mod.PRECOMPILED_DIR, "manifest.json"
        )
        precompiled_mod.clear_caches()
        kernel_map = _resolve_kernel_map(backend)

    # Outside Target context: exercise real GPU auto-detection via mocked torch.cuda!
    assert Target.current(allow_none=True) is None
    for hk, hv, d in configs:
        assert flash_qla.has_precompiled(
            num_qk_heads=hk, num_v_heads=hv, head_dim=d
        ), f"has_precompiled False for {(hk, hv, d)} on {arch}"

    t0 = time.monotonic()
    for spec in specs:
        wrapper = kernel_map[spec["kernel"]]
        kwargs = _hydrate_kwargs(spec["kwargs"])
        mod = wrapper(*spec["args"], **kwargs)
        assert callable(mod), f"Expected callable TVM-FFI module, got {type(mod)}"
    dt = time.monotonic() - t0
    print(
        "VERIFY_RESULT:"
        + json.dumps({"arch": arch, "checked": len(specs), "seconds": round(dt, 3)})
    )


def _dedup_specs(specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for spec in specs:
        sig = json.dumps(spec, sort_keys=True, separators=(",", ":"))
        if sig not in seen:
            seen.add(sig)
            unique.append(spec)
    return unique


def _chunk_list(items: list[Any], size: int) -> list[list[Any]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def _invoke_subprocess(args: list[str], repo_root: Path) -> str:
    env = {**os.environ}
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{repo_root}{os.pathsep}{existing}" if existing else str(repo_root)
    )
    cmd = [sys.executable]
    if getattr(sys, "_is_gil_enabled", lambda: True)() is False:
        cmd += ["-X", "gil=0"]
    cmd += [os.path.abspath(__file__), *args]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(
            f"Subprocess failed ({' '.join(args)}):\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return res.stdout


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archs",
        default=",".join(DEFAULT_ARCHS),
        help="Comma-separated SM targets (e.g. sm_90a,sm_100a,sm_103a,sm_120a).",
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        type=parse_config,
        default=list(DEFAULT_CONFIGS),
        help="Head configs as K_heads,V_heads,head_dim (e.g. 16,32,128).",
    )
    parser.add_argument(
        "--arch-configs",
        nargs="+",
        type=parse_arch_config,
        default=[],
        metavar="ARCH:K_HEADS,V_HEADS,HEAD_DIM",
        help="Head configs compiled for one of --archs only (e.g. sm_90a:2,6,128).",
    )
    parser.add_argument(
        "--output",
        default=str(Path(__file__).resolve().parent.parent / "flash_qla" / "precompiled"),
        help="Output directory for manifest.json and kernels/*.so.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count() or 4,
        help="Max concurrent compiler worker subprocesses.",
    )
    parser.add_argument(
        "--no-training",
        action="store_true",
        help="Only compile inference/serving kernels (skip backward kernels).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify every compiled kernel loads with zero JIT in fresh processes.",
    )
    # Internal worker dispatch flags.
    parser.add_argument("--_worker", nargs=3, metavar=("ARCH", "OUT_DIR", "SPECS_JSON"))
    parser.add_argument(
        "--_verify-worker",
        nargs=4,
        metavar=("ARCH", "OUT_DIR", "SPECS_JSON", "CONFIGS_JSON"),
    )
    args = parser.parse_args()

    if args._worker:
        _run_compile_worker(*args._worker)
        return
    if args._verify_worker:
        _run_verify_worker(*args._verify_worker)
        return

    archs = [a.strip() for a in args.archs.split(",") if a.strip()]
    configs: list[tuple[int, int, int]] = list(dict.fromkeys(args.configs))
    for arch, _ in args.arch_configs:
        if arch not in archs:
            parser.error(f"--arch-configs names {arch}, which is not among --archs")
    configs_by_arch = {
        arch: list(dict.fromkeys(configs + [c for a, c in args.arch_configs if a == arch]))
        for arch in archs
    }
    include_training = not args.no_training
    out_dir = Path(args.output).resolve()
    (out_dir / "kernels").mkdir(parents=True, exist_ok=True)
    repo_root = Path(__file__).resolve().parent.parent

    specs_by_arch: dict[str, list[dict[str, Any]]] = {}
    total_kernels = 0
    for arch in archs:
        specs = _dedup_specs(
            build_specs(arch, configs_by_arch[arch], include_training=include_training)
        )
        specs_by_arch[arch] = specs
        total_kernels += len(specs)

    workers = max(1, min(args.workers, total_kernels))
    # Small per-subprocess batches saturate all cores and avoid straggler tails
    # while amortizing tilelang's ~2s import overhead.
    batch_size = max(1, min(6, math.ceil(total_kernels / (workers * 2))))

    print(
        f"Precompiling {total_kernels} FlashQLA kernels across {len(archs)} archs "
        f"({', '.join(archs)}) and {len(configs)} configs "
        f"(+{len(args.arch_configs)} for one arch) with {workers} workers "
        f"(batch_size={batch_size}) -> {out_dir}"
    )

    t0 = time.monotonic()
    all_kernels: dict[str, str] = {}
    tilelang_version = ""
    cuda_version = ""

    with tempfile.TemporaryDirectory(prefix="flash_qla_precompile_") as tmp:
        tasks: list[tuple[str, int, Path]] = []
        for arch, specs in specs_by_arch.items():
            for idx, chunk in enumerate(_chunk_list(specs, batch_size)):
                p = Path(tmp) / f"{arch}_{idx}.json"
                p.write_text(json.dumps(chunk), encoding="utf-8")
                tasks.append((arch, len(chunk), p))

        done_kernels = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {
                pool.submit(
                    _invoke_subprocess,
                    ["--_worker", arch, str(out_dir), str(path)],
                    repo_root,
                ): (arch, count)
                for arch, count, path in tasks
            }
            for fut in concurrent.futures.as_completed(futs):
                arch, count = futs[fut]
                stdout = fut.result()
                result_line = next(
                    (
                        line.removeprefix("PRECOMPILE_RESULT:")
                        for line in reversed(stdout.splitlines())
                        if line.startswith("PRECOMPILE_RESULT:")
                    ),
                    None,
                )
                if result_line is None:
                    raise RuntimeError(f"Worker for {arch} produced no result:\n{stdout}")
                meta = json.loads(result_line)
                tilelang_version = meta["tilelang_version"]
                cuda_version = meta["cuda_version"]
                all_kernels.update(meta["kernels"])
                done_kernels += count
                print(
                    f"  [{done_kernels:4d}/{total_kernels}] {arch} (+{count}) "
                    f"elapsed={time.monotonic() - t0:.1f}s",
                    flush=True,
                )

    manifest = {
        "version": 1,
        "tilelang_version": tilelang_version,
        "cuda_version": cuda_version,
        "configs": {arch: [list(c) for c in configs_by_arch[arch]] for arch in archs},
        "kernels": dict(sorted(all_kernels.items())),
    }
    manifest_tmp = out_dir / f".manifest.{os.getpid()}.tmp"
    manifest_tmp.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(manifest_tmp, out_dir / "manifest.json")

    total_bytes = sum(
        (out_dir / rel).stat().st_size for rel in manifest["kernels"].values()
    )
    print(
        f"Done: {len(manifest['kernels'])} unique kernels "
        f"({total_bytes / (1024**2):.2f} MiB) in {time.monotonic() - t0:.1f}s"
    )

    if args.verify:
        print("Verifying all precompiled kernels load without JIT...")
        with tempfile.TemporaryDirectory(prefix="flash_qla_verify_") as tmp:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(archs)) as pool:
                futs = {}
                for arch, specs in specs_by_arch.items():
                    p = Path(tmp) / f"verify_{arch}.json"
                    p.write_text(json.dumps(specs), encoding="utf-8")
                    futs[
                        pool.submit(
                            _invoke_subprocess,
                            [
                                "--_verify-worker",
                                arch,
                                str(out_dir),
                                str(p),
                                json.dumps([list(c) for c in configs_by_arch[arch]]),
                            ],
                            repo_root,
                        )
                    ] = arch
                for fut in concurrent.futures.as_completed(futs):
                    stdout = fut.result()
                    line = next(
                        l.removeprefix("VERIFY_RESULT:")
                        for l in reversed(stdout.splitlines())
                        if l.startswith("VERIFY_RESULT:")
                    )
                    print("  verified:", json.loads(line))


if __name__ == "__main__":
    main()
