# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

__version__ = "0.1.4"

from flash_qla.ops.gated_delta_rule.chunk import (
    chunk_gated_delta_rule_fwd,
    chunk_gated_delta_rule_bwd,
    chunk_gated_delta_rule,
    warmup,
)
from flash_qla.precompiled import (
    has_precompiled,
    precompiled_archs,
    precompiled_configs,
)

__all__ = [
    "chunk_gated_delta_rule_fwd",
    "chunk_gated_delta_rule_bwd",
    "chunk_gated_delta_rule",
    "warmup",
    "has_precompiled",
    "precompiled_archs",
    "precompiled_configs",
]
