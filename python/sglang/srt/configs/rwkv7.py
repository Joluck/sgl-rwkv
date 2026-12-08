# Copyright 2025 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""RWKV-7 model configuration for SGLang."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from transformers.configuration_utils import PretrainedConfig

from sglang.srt.configs.linear_attn_model_registry import (
    LinearAttnModelSpec,
    register_linear_attn_model,
)
from sglang.srt.configs.mamba_utils import (
    BaseLinearStateParams,
    mamba2_state_dtype,
)
from sglang.srt.distributed.utils import divide


@dataclass(kw_only=True, frozen=True)
class RWKV7StateShape:
    """Per-layer recurrent state shapes for RWKV-7 inside MambaPool.

    Each RWKV-7 layer maintains:
      - ``conv``: a single ``(2 * hidden_size, 1)`` tensor packed as
        ``[attn_shift_state (hidden_size), ffn_shift_state (hidden_size)]``
        so that all MambaPool / MambaRadixCache slot clear, COW copy, and
        decode tracking ops handle both token-shift states atomically.
      - ``temporal``: the per-head WKV matrix state of shape
        ``(num_heads // tp_size, head_dim, head_v_dim)``.
    """

    conv: List[tuple[int, int]]
    temporal: tuple[int, int, int]

    disable_conv_window_dedup: bool = False
    conv_shard_groups: Optional[List[int]] = None

    hidden_size: int
    num_heads: int
    head_dim: int
    head_v_dim: int
    conv_kernel: int = 2
    num_k_heads_per_tp: int = 1

    @staticmethod
    def create(
        *,
        tp_world_size: int,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        head_v_dim: int,
    ) -> "RWKV7StateShape":
        num_heads_per_tp = divide(num_heads, tp_world_size)
        # Replicated across TP ranks: token shift runs on pre-projection LayerNorm
        # outputs (full hidden_size) before ColumnParallelLinear.
        conv_state_shape = (2 * hidden_size, 1)
        temporal_state_shape = (num_heads_per_tp, head_dim, head_v_dim)
        return RWKV7StateShape(
            conv=[conv_state_shape],
            temporal=temporal_state_shape,
            hidden_size=hidden_size,
            num_heads=num_heads,
            head_dim=head_dim,
            head_v_dim=head_v_dim,
            conv_kernel=2,
            num_k_heads_per_tp=num_heads_per_tp,
        )


@dataclass(kw_only=True, frozen=True)
class RWKV7CacheParams(BaseLinearStateParams):
    shape: RWKV7StateShape


class RWKV7Config(PretrainedConfig):
    """Configuration class for RWKV-7 (``model_type = 'rwkv7_hf'``)."""

    model_type = "rwkv7_hf"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        attn_mode: str = "chunk",
        hidden_size: int = 2048,
        hidden_ratio: Optional[int] = 4,
        intermediate_size: Optional[int] = None,
        num_hidden_layers: int = 24,
        head_dim: Optional[int] = 64,
        num_heads: Optional[int] = None,
        decay_low_rank_dim: int = 64,
        gate_low_rank_dim: int = 128,
        a_low_rank_dim: int = 64,
        v_low_rank_dim: int = 16,
        hidden_act: str = "sqrelu",
        max_position_embeddings: int = 2048,
        norm_first: bool = True,
        norm_bias: bool = True,
        norm_eps: float = 1e-5,
        attn: Optional[dict] = None,
        use_cache: bool = True,
        pad_token_id: Optional[int] = None,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        tie_word_embeddings: bool = False,
        initializer_range: float = 0.02,
        fuse_norm: bool = True,
        fuse_cross_entropy: bool = True,
        lm_head_chunk_size: int = 4096,
        use_l2warp: bool = True,
        vocab_size: int = 32000,
        value_dim: Optional[int | list[int]] = None,
        mamba_chunk_size: int = 64,
        **kwargs,
    ):
        self.attn_mode = attn_mode
        self.hidden_size = hidden_size
        self.hidden_ratio = hidden_ratio
        self.intermediate_size = intermediate_size
        self.norm_first = norm_first
        self.num_hidden_layers = num_hidden_layers

        if head_dim is None and num_heads is not None:
            head_dim = int(hidden_size // num_heads)
        elif head_dim is not None and num_heads is None:
            num_heads = int(hidden_size // head_dim)

        if value_dim is None:
            value_dim = [hidden_size] * num_hidden_layers
        elif isinstance(value_dim, int):
            value_dim = [value_dim] * num_hidden_layers
        else:
            value_dim = list(value_dim)

        self.head_dim = head_dim
        self.num_heads = num_heads
        self.value_dim = value_dim

        self.decay_low_rank_dim = decay_low_rank_dim
        self.gate_low_rank_dim = gate_low_rank_dim
        self.a_low_rank_dim = a_low_rank_dim
        self.v_low_rank_dim = v_low_rank_dim
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.norm_bias = norm_bias
        self.norm_eps = norm_eps
        self.attn = attn
        self.use_cache = use_cache
        self.initializer_range = initializer_range
        self.fuse_norm = fuse_norm
        self.fuse_cross_entropy = fuse_cross_entropy
        self.lm_head_chunk_size = lm_head_chunk_size
        self.use_l2warp = use_l2warp
        self.vocab_size = vocab_size
        # Chunk size for RWKV-7 chunked prefill and MambaRadixCache tracking.
        self.mamba_chunk_size = mamba_chunk_size

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

    @property
    def full_attention_layer_ids(self) -> list[int]:
        if self.attn is not None and "layers" in self.attn:
            return list(self.attn["layers"])
        return []

    @property
    def linear_layer_ids(self) -> list[int]:
        full = set(self.full_attention_layer_ids)
        return [i for i in range(self.num_hidden_layers) if i not in full]

    @property
    def mamba2_cache_params(self) -> RWKV7CacheParams:
        from sglang.srt.runtime_context import get_parallel

        tp_world_size = get_parallel().tp_size
        v_dim = self.value_dim[0] if self.value_dim else self.hidden_size
        if any(v != v_dim for v in self.value_dim):
            raise ValueError(
                f"SGLang RWKV7 MambaPool requires uniform value_dim across layers, got {self.value_dim}"
            )
        head_v_dim = int(v_dim // self.num_heads)
        shape = RWKV7StateShape.create(
            tp_world_size=tp_world_size,
            hidden_size=self.hidden_size,
            num_heads=self.num_heads,
            head_dim=self.head_dim,
            head_v_dim=head_v_dim,
        )
        return RWKV7CacheParams(
            shape=shape,
            layers=self.linear_layer_ids,
            dtype=mamba2_state_dtype(self),
        )


register_linear_attn_model(
    LinearAttnModelSpec(
        config_class=RWKV7Config,
        backend_class_name="sglang.srt.layers.attention.linear.rwkv7_backend.RWKV7AttnBackend",
        arch_names=["RWKV7ForCausalLM"],
        uses_mamba_radix_cache=True,
        support_mamba_cache=True,
        support_mamba_cache_extra_buffer=True,
    )
)
