# SPDX-License-Identifier: Apache-2.0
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
# ==============================================================================
"""Inference-only RWKV-7 model for SGLang with O(1) recurrent state caching.

Uses SGLang's MambaPool / MambaRadixCache via ``RWKV7AttnBackend`` so that:
  - Per-request memory is constant O(1) regardless of context length (up to 128k+).
  - Prefill / extend uses TensorCore DPLR chunking (chunk_size=64) and supports
    chunked prefill + prefix caching.
  - Decode uses in-place fused recurrent Triton kernels with full CUDA Graph support.
"""

from __future__ import annotations

import logging
from typing import Iterable, Optional, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.ops.attention.fla.rwkv7 import (
    rwkv7_addcmul_6,
    rwkv7_fused_lora_4,
    rwkv7_gate_output_correction,
    rwkv7_groupnorm_gate_output_correction,
    rwkv7_k_update,
    rwkv7_pre_wkv_prepare,
    rwkv7_sqrelu,
)
from sglang.srt.configs.rwkv7 import RWKV7Config
from sglang.srt.distributed.utils import divide
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils.common import add_prefix, set_weight_attrs
from sglang.srt.layers.utils.layer_list import make_layers
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_utils.forward_batch import get_forward_batch
from sglang.srt.model_loader.weight_utils import (
    default_weight_loader,
    sharded_weight_loader,
)
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)

_DECAY_SCALE: float = -0.6065306597126334  # -exp(-0.5)


class RWKV7LoRA(nn.Module):
    """TP-aware low-rank adapter used by RWKV-7 Time-Mix.

    Down-projection is replicated (small rank, e.g. 64/96/320) and up-projection
    is column-sharded by attention heads across TP ranks (zero all-reduce).
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        low_rank_dim: int,
        bias: bool = True,
        activation: Optional[str] = "tanh",
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.down = ReplicatedLinear(
            input_size=input_dim,
            output_size=low_rank_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("down", prefix),
        )
        if activation is None:
            self.act = None
        elif activation == "tanh":
            self.act = torch.tanh
        elif activation == "sigmoid":
            self.act = torch.sigmoid
        elif activation == "relu":
            self.act = F.relu
        else:
            raise ValueError(f"Unsupported RWKV7 LoRA activation: {activation!r}")
        self.up = ColumnParallelLinear(
            input_size=low_rank_dim,
            output_size=output_dim,
            bias=bias,
            gather_output=False,
            quant_config=quant_config,
            prefix=add_prefix("up", prefix),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.down(x)
        if self.act is not None:
            h = self.act(h)
        out, _ = self.up(h)
        return out


class RWKV7Attention(nn.Module):
    """RWKV-7 Time-Mix block with O(1) recurrent state via RWKV7AttnBackend."""

    def __init__(
        self,
        config: RWKV7Config,
        layer_idx: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.key_dim = config.hidden_size
        self.value_dim = config.value_dim[layer_idx]
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.head_v_dim = int(self.value_dim // self.num_heads)

        self.tp_size = get_parallel().tp_size
        self.num_heads_per_tp = divide(self.num_heads, self.tp_size)
        self.key_dim_per_tp = self.num_heads_per_tp * self.head_dim
        self.value_dim_per_tp = self.num_heads_per_tp * self.head_v_dim

        # Token-shift interpolation vectors (replicated across TP, applied before projections)
        self.x_r = nn.Parameter(torch.empty(self.hidden_size))
        self.x_w = nn.Parameter(torch.empty(self.hidden_size))
        self.x_k = nn.Parameter(torch.empty(self.hidden_size))
        self.x_v = nn.Parameter(torch.empty(self.hidden_size))
        self.x_a = nn.Parameter(torch.empty(self.hidden_size))
        self.x_g = nn.Parameter(torch.empty(self.hidden_size))

        # Per-head/per-channel key & output-correction parameters (TP-sharded by head)
        self.k_k = nn.Parameter(torch.empty(self.key_dim_per_tp))
        self.k_a = nn.Parameter(torch.empty(self.key_dim_per_tp))
        self.r_k = nn.Parameter(torch.empty(self.num_heads_per_tp, self.head_dim))
        for param in (self.k_k, self.k_a, self.r_k):
            set_weight_attrs(
                param, {"weight_loader": sharded_weight_loader(0, parallel_group="tp")}
            )

        self.r_proj = ColumnParallelLinear(
            input_size=self.hidden_size,
            output_size=self.key_dim,
            bias=False,
            gather_output=False,
            quant_config=quant_config,
            prefix=add_prefix("r_proj", prefix),
        )
        self.k_proj = ColumnParallelLinear(
            input_size=self.hidden_size,
            output_size=self.key_dim,
            bias=False,
            gather_output=False,
            quant_config=quant_config,
            prefix=add_prefix("k_proj", prefix),
        )
        self.v_proj = ColumnParallelLinear(
            input_size=self.hidden_size,
            output_size=self.value_dim,
            bias=False,
            gather_output=False,
            quant_config=quant_config,
            prefix=add_prefix("v_proj", prefix),
        )
        self.o_proj = RowParallelLinear(
            input_size=self.value_dim,
            output_size=self.hidden_size,
            bias=False,
            input_is_parallel=True,
            quant_config=quant_config,
            prefix=add_prefix("o_proj", prefix),
        )

        self.w_lora = RWKV7LoRA(
            self.hidden_size,
            self.key_dim,
            low_rank_dim=config.decay_low_rank_dim,
            bias=True,
            activation="tanh",
            quant_config=quant_config,
            prefix=add_prefix("w_lora", prefix),
        )
        if layer_idx != 0:
            self.v_lora = RWKV7LoRA(
                self.hidden_size,
                self.value_dim,
                low_rank_dim=config.v_low_rank_dim,
                bias=True,
                activation=None,
                quant_config=quant_config,
                prefix=add_prefix("v_lora", prefix),
            )
        self.a_lora = RWKV7LoRA(
            self.hidden_size,
            self.key_dim,
            low_rank_dim=config.a_low_rank_dim,
            bias=True,
            activation=None,
            quant_config=quant_config,
            prefix=add_prefix("a_lora", prefix),
        )
        self.g_lora = RWKV7LoRA(
            self.hidden_size,
            self.value_dim,
            low_rank_dim=config.gate_low_rank_dim,
            bias=False,
            activation="sigmoid",
            quant_config=quant_config,
            prefix=add_prefix("g_lora", prefix),
        )

        # GroupNorm operates per head (num_groups == num_heads), so sharding by
        # heads across TP ranks is exact with zero communication.
        self.g_norm = nn.GroupNorm(
            num_groups=self.num_heads_per_tp,
            num_channels=self.value_dim_per_tp,
            eps=self.head_dim * config.norm_eps,
            affine=True,
        )
        set_weight_attrs(
            self.g_norm.weight,
            {"weight_loader": sharded_weight_loader(0, parallel_group="tp")},
        )
        set_weight_attrs(
            self.g_norm.bias,
            {"weight_loader": sharded_weight_loader(0, parallel_group="tp")},
        )

        self.quant_config = quant_config
        self._r_w = config.decay_low_rank_dim
        self._r_a = config.a_low_rank_dim
        self._r_v = config.v_low_rank_dim if layer_idx != 0 else 0
        self._r_g = config.gate_low_rank_dim
        self._can_fuse_lora = (
            quant_config is None
            and self.key_dim_per_tp == self.value_dim_per_tp
            and self._r_w % 32 == 0
            and self._r_a % 32 == 0
            and self._r_g % 32 == 0
            and (layer_idx == 0 or self._r_v % 32 == 0)
        )
        self.register_buffer("_w_down_packed", None, persistent=False)

    def prepare_fused_lora(self) -> None:
        """Pack the 4 LoRA down-projection weights for fused 2-kernel execution."""
        if not self._can_fuse_lora:
            return
        parts = [self.w_lora.down.weight.data, self.a_lora.down.weight.data]
        if self.layer_idx != 0:
            parts.append(self.v_lora.down.weight.data)
        parts.append(self.g_lora.down.weight.data)
        self.register_buffer(
            "_w_down_packed", torch.cat(parts, dim=0).contiguous(), persistent=False
        )

    @eager_on_graph
    def _eager_token_shift(self, x: torch.Tensor, out: torch.Tensor) -> None:
        forward_batch = get_forward_batch()
        attn_backend = get_attn_backend()
        rwkv_backend = getattr(attn_backend, "linear_attn_backend", attn_backend)
        rwkv_backend.token_shift(
            x, layer_id=self.layer_idx, state_offset=0, forward_batch=forward_batch, out=out
        )

    @eager_on_graph
    def _eager_wkv(
        self,
        r: torch.Tensor,
        w: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        kk: torch.Tensor,
        a: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        forward_batch = get_forward_batch()
        attn_backend = get_attn_backend()
        rwkv_backend = getattr(attn_backend, "linear_attn_backend", attn_backend)
        rwkv_backend.wkv(
            r=r,
            w=w,
            k=k,
            v=v,
            kk=kk,
            a=a,
            layer_id=self.layer_idx,
            forward_batch=forward_batch,
            out=out,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        v_first: Optional[torch.Tensor] = None,
        pre_mixed: Optional[Tuple[torch.Tensor, ...]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        num_tokens = hidden_states.shape[0]
        in_bcg = is_in_breakable_cuda_graph()
        attn_backend = get_attn_backend()
        rwkv_backend = getattr(attn_backend, "linear_attn_backend", attn_backend)

        # 1. Token shift + 6-way interpolation
        if pre_mixed is not None:
            xr, xw, xk, xv, xa, xg = pre_mixed
        else:
            if in_bcg:
                delta = torch.empty_like(hidden_states)
                self._eager_token_shift(hidden_states, delta)
            else:
                delta = rwkv_backend.token_shift(
                    hidden_states,
                    layer_id=self.layer_idx,
                    state_offset=0,
                    forward_batch=forward_batch,
                )
            xr, xw, xk, xv, xa, xg = rwkv7_addcmul_6(
                hidden_states,
                delta,
                self.x_r,
                self.x_w,
                self.x_k,
                self.x_v,
                self.x_a,
                self.x_g,
            )

        # 2. Projections & low-rank adapters
        r, _ = self.r_proj(xr)
        k, _ = self.k_proj(xk)
        v, _ = self.v_proj(xv)

        if self._w_down_packed is not None and num_tokens <= 1024:
            w, a, v_gate, g = rwkv7_fused_lora_4(
                xw=xw,
                xa=xa,
                xv=xv,
                xg=xg,
                w_down_packed=self._w_down_packed,
                w_up=self.w_lora.up.weight,
                b_w=self.w_lora.up.bias,
                a_up=self.a_lora.up.weight,
                b_a=self.a_lora.up.bias,
                v_up=self.v_lora.up.weight if self.layer_idx != 0 else None,
                b_v=self.v_lora.up.bias if self.layer_idx != 0 else None,
                g_up=self.g_lora.up.weight,
                r_w=self._r_w,
                r_a=self._r_a,
                r_v=self._r_v,
                r_g=self._r_g,
            )
        else:
            w = _DECAY_SCALE * self.w_lora(xw).sigmoid()
            v_gate = self.v_lora(xv).sigmoid() if self.layer_idx != 0 else None
            a = self.a_lora(xa).sigmoid()
            g = self.g_lora(xg)

        # 3. Fused key normalization (kk), ICL key update (k), and optional v_first lerp
        if self.layer_idx == 0:
            v_first = v
            if self.head_dim == self.head_v_dim:
                kk, k_h, _ = rwkv7_pre_wkv_prepare(
                    k=k,
                    a=a,
                    k_k=self.k_k,
                    k_a=self.k_a,
                    head_dim=self.head_dim,
                )
                v_h = v.view(num_tokens, self.num_heads_per_tp, self.head_v_dim)
            else:
                kk = F.normalize(
                    (k * self.k_k).view(num_tokens, self.num_heads_per_tp, self.head_dim),
                    dim=-1,
                    p=2.0,
                )
                k_h = rwkv7_k_update(k, a, self.k_a).view(
                    num_tokens, self.num_heads_per_tp, self.head_dim
                )
                v_h = v.view(num_tokens, self.num_heads_per_tp, self.head_v_dim)
        else:
            assert v_first is not None and v_gate is not None
            if self.head_dim == self.head_v_dim:
                kk, k_h, v_h = rwkv7_pre_wkv_prepare(
                    k=k,
                    a=a,
                    k_k=self.k_k,
                    k_a=self.k_a,
                    v=v,
                    v_first=v_first,
                    v_gate=v_gate,
                    head_dim=self.head_dim,
                )
                assert v_h is not None
            else:
                v = torch.lerp(v, v_first, v_gate)
                kk = F.normalize(
                    (k * self.k_k).view(num_tokens, self.num_heads_per_tp, self.head_dim),
                    dim=-1,
                    p=2.0,
                )
                k_h = rwkv7_k_update(k, a, self.k_a).view(
                    num_tokens, self.num_heads_per_tp, self.head_dim
                )
                v_h = v.view(num_tokens, self.num_heads_per_tp, self.head_v_dim)

        r_h = r.view(num_tokens, self.num_heads_per_tp, self.head_dim)
        w_h = w.view(num_tokens, self.num_heads_per_tp, self.head_dim)
        a_h = a.view(num_tokens, self.num_heads_per_tp, self.head_dim)

        # 4. WKV recurrence (MambaPool temporal state updated in-place)
        if in_bcg:
            o_h = torch.empty_like(v_h)
            self._eager_wkv(r_h, w_h, k_h, v_h, kk, a_h, o_h)
        else:
            o_h = rwkv_backend.wkv(
                r=r_h,
                w=w_h,
                k=k_h,
                v=v_h,
                kk=kk,
                a=a_h,
                layer_id=self.layer_idx,
                forward_batch=forward_batch,
            )

        # 5. Fused per-head GroupNorm + residual key-value output correction + gate -> out_proj
        o = rwkv7_groupnorm_gate_output_correction(
            o=o_h.reshape(num_tokens, self.value_dim_per_tp),
            gn_weight=self.g_norm.weight,
            gn_bias=self.g_norm.bias,
            eps=self.g_norm.eps,
            r=r_h,
            k=k_h,
            r_k=self.r_k,
            v=v_h,
            g=g,
        )
        o, _ = self.o_proj(o)
        return o, v_first


class RWKV7FeedForward(nn.Module):
    """RWKV-7 Channel-Mix block with token shift and squared ReLU."""

    def __init__(
        self,
        config: RWKV7Config,
        layer_idx: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        hidden_ratio = config.hidden_ratio if config.hidden_ratio is not None else 4
        if config.intermediate_size is not None:
            intermediate_size = config.intermediate_size
        else:
            intermediate_size = int(config.hidden_size * hidden_ratio)
            intermediate_size = 32 * ((intermediate_size + 32 - 1) // 32)
        self.intermediate_size = intermediate_size

        if config.hidden_act != "sqrelu":
            raise ValueError(
                f"RWKV7FeedForward only supports hidden_act='sqrelu', got {config.hidden_act!r}"
            )

        self.x_k = nn.Parameter(torch.empty(self.hidden_size))
        self.key = ColumnParallelLinear(
            input_size=self.hidden_size,
            output_size=self.intermediate_size,
            bias=False,
            gather_output=False,
            quant_config=quant_config,
            prefix=add_prefix("key", prefix),
        )
        self.value = RowParallelLinear(
            input_size=self.intermediate_size,
            output_size=self.hidden_size,
            bias=False,
            input_is_parallel=True,
            quant_config=quant_config,
            prefix=add_prefix("value", prefix),
        )

    @eager_on_graph
    def _eager_token_shift(self, x: torch.Tensor, out: torch.Tensor) -> None:
        forward_batch = get_forward_batch()
        attn_backend = get_attn_backend()
        rwkv_backend = getattr(attn_backend, "linear_attn_backend", attn_backend)
        rwkv_backend.token_shift(
            x,
            layer_id=self.layer_idx,
            state_offset=self.hidden_size,
            forward_batch=forward_batch,
            out=out,
        )

    def forward(
        self,
        x: torch.Tensor,
        forward_batch: ForwardBatch,
        pre_shifted: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if pre_shifted is not None:
            x_shifted = pre_shifted
        else:
            # state_offset = hidden_size -> FFN shift state slice in conv[0]
            if is_in_breakable_cuda_graph():
                delta = torch.empty_like(x)
                self._eager_token_shift(x, delta)
            else:
                attn_backend = get_attn_backend()
                rwkv_backend = getattr(attn_backend, "linear_attn_backend", attn_backend)
                delta = rwkv_backend.token_shift(
                    x,
                    layer_id=self.layer_idx,
                    state_offset=self.hidden_size,
                    forward_batch=forward_batch,
                )
            x_shifted = x.addcmul(delta, self.x_k)
        k, _ = self.key(x_shifted)
        k = rwkv7_sqrelu(k)
        out, _ = self.value(k)
        return out


class RWKV7Block(nn.Module):
    """Single RWKV-7 decoder layer: [pre_norm] -> Time-Mix -> Channel-Mix."""

    def __init__(
        self,
        config: RWKV7Config,
        layer_idx: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.layer_idx = layer_idx
        if config.norm_first and layer_idx == 0:
            self.pre_norm = nn.LayerNorm(
                config.hidden_size,
                bias=config.norm_bias,
                eps=config.norm_eps,
            )
        self.attn_norm = nn.LayerNorm(
            config.hidden_size,
            bias=config.norm_bias,
            eps=config.norm_eps,
        )
        self.attn = RWKV7Attention(
            config=config,
            layer_idx=layer_idx,
            quant_config=quant_config,
            prefix=add_prefix("attn", prefix),
        )
        self.ffn_norm = nn.LayerNorm(
            config.hidden_size,
            bias=config.norm_bias,
            eps=config.norm_eps,
        )
        self.ffn = RWKV7FeedForward(
            config=config,
            layer_idx=layer_idx,
            quant_config=quant_config,
            prefix=add_prefix("ffn", prefix),
        )

    @eager_on_graph
    def _eager_track_decode_state(self) -> None:
        forward_batch = get_forward_batch()
        attn_backend = get_attn_backend()
        rwkv_backend = getattr(attn_backend, "linear_attn_backend", attn_backend)
        rwkv_backend.track_decode_state(self.layer_idx, forward_batch)

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        v_first: Optional[torch.Tensor] = None,
        pending_add: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        in_bcg = is_in_breakable_cuda_graph()
        attn_backend = get_attn_backend()
        rwkv_backend = getattr(attn_backend, "linear_attn_backend", attn_backend)

        if not in_bcg and rwkv_backend.is_pure_decode():
            residual = (
                self.pre_norm(hidden_states)
                if hasattr(self, "pre_norm")
                else hidden_states
            )
            residual, xr, xw, xk, xv, xa, xg = rwkv_backend.add_ln_token_shift_mix6_decode(
                residual=residual,
                prev_out=pending_add,
                ln_weight=self.attn_norm.weight,
                ln_bias=self.attn_norm.bias,
                eps=self.attn_norm.eps,
                layer_id=self.layer_idx,
                x_r=self.attn.x_r,
                x_w=self.attn.x_w,
                x_k=self.attn.x_k,
                x_v=self.attn.x_v,
                x_a=self.attn.x_a,
                x_g=self.attn.x_g,
            )
            attn_out, v_first = self.attn(
                residual,
                forward_batch,
                v_first=v_first,
                pre_mixed=(xr, xw, xk, xv, xa, xg),
            )
            residual, x_shifted = rwkv_backend.add_ln_token_shift_mix1_decode(
                residual=residual,
                attn_out=attn_out,
                ln_weight=self.ffn_norm.weight,
                ln_bias=self.ffn_norm.bias,
                eps=self.ffn_norm.eps,
                layer_id=self.layer_idx,
                ffn_x_k=self.ffn.x_k,
            )
            ffn_out = self.ffn(residual, forward_batch, pre_shifted=x_shifted)
            rwkv_backend.track_decode_state(self.layer_idx, forward_batch)
            return residual, v_first, ffn_out

        if pending_add is not None:
            hidden_states = hidden_states + pending_add
        residual = (
            self.pre_norm(hidden_states)
            if hasattr(self, "pre_norm")
            else hidden_states
        )
        attn_in = self.attn_norm(residual)
        attn_out, v_first = self.attn(attn_in, forward_batch, v_first=v_first)
        hidden_states = residual + attn_out

        residual = hidden_states
        ffn_in = self.ffn_norm(hidden_states)
        ffn_out = self.ffn(ffn_in, forward_batch)
        hidden_states = residual + ffn_out

        # Snapshot decode state AFTER both attention and FFN have updated conv[0] & temporal.
        if in_bcg:
            self._eager_track_decode_state()
        else:
            rwkv_backend.track_decode_state(self.layer_idx, forward_batch)

        return hidden_states, v_first, None


class RWKV7Model(nn.Module):
    """RWKV-7 backbone without the language modeling head."""

    def __init__(
        self,
        config: RWKV7Config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.config = config
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=add_prefix("embed_tokens", prefix),
        )
        self.layers = make_layers(
            config.num_hidden_layers,
            lambda idx, prefix: RWKV7Block(
                config=config,
                layer_idx=idx,
                quant_config=quant_config,
                prefix=prefix,
            ),
            prefix=add_prefix("layers", prefix),
        )
        self.norm = nn.LayerNorm(
            config.hidden_size,
            bias=config.norm_bias,
            eps=config.norm_eps,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        del positions
        hidden_states = (
            input_embeds
            if input_embeds is not None
            else self.embed_tokens(input_ids)
        )
        v_first = None
        pending_add = None
        for layer in self.layers:
            hidden_states, v_first, pending_add = layer(
                hidden_states,
                forward_batch,
                v_first=v_first,
                pending_add=pending_add,
            )
        if pending_add is not None:
            hidden_states = hidden_states + pending_add
        hidden_states = self.norm(hidden_states)
        return hidden_states


class RWKV7ForCausalLM(nn.Module):
    """RWKV-7 Causal Language Model for SGLang."""

    def __init__(
        self,
        config: RWKV7Config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.config = config
        self.quant_config = quant_config

        self.model = RWKV7Model(
            config=config,
            quant_config=quant_config,
            prefix=add_prefix("model", prefix),
        )
        if config.tie_word_embeddings:
            self.lm_head = self.model.embed_tokens
        else:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                prefix=add_prefix("lm_head", prefix),
            )
        self.logits_processor = LogitsProcessor(config)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        hidden_states = self.model(
            input_ids=input_ids,
            positions=positions,
            forward_batch=forward_batch,
            input_embeds=input_embeds,
        )
        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> Set[str]:
        params_dict = dict(self.named_parameters())
        loaded_params: Set[str] = set()

        def _load_one(target_name: str, tensor: torch.Tensor) -> None:
            if target_name not in params_dict:
                logger.warning(f"Skipping parameter {target_name} - not found in model")
                return
            param = params_dict[target_name]
            # Token-shift x_* parameters are stored as [1, 1, D] in HF checkpoints;
            # squeeze to 1D [D] to match our parameter shape.
            if param.ndim == 1 and tensor.ndim == 3 and tensor.shape[:2] == (1, 1):
                tensor = tensor.reshape(-1)
            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            weight_loader(param, tensor)
            loaded_params.add(target_name)

        for name, loaded_weight in weights:
            # Handle legacy RWKV-7 v1 packed x_x -> (x_r, x_w, x_k, x_v, x_a, x_g)
            if name.endswith(".attn.x_x"):
                prefix = name[: -len("x_x")]
                for idx, suffix in enumerate(
                    ("x_r", "x_w", "x_k", "x_v", "x_a", "x_g")
                ):
                    _load_one(prefix + suffix, loaded_weight[idx].reshape(-1))
                continue

            # Remap HF checkpoint names to SGLang module names
            if name.startswith("model.embeddings."):
                name = "model.embed_tokens." + name[len("model.embeddings.") :]
            name = name.replace(".lora.0.", ".down.")
            name = name.replace(".lora.2.", ".up.")

            _load_one(name, loaded_weight)

        unloaded_params = set(params_dict.keys()) - loaded_params
        if unloaded_params:
            logger.warning(
                f"The following RWKV-7 parameters were not loaded: {sorted(unloaded_params)}"
            )

        for layer in self.model.layers:
            layer.attn.prepare_fused_lora()

        return loaded_params


EntryClass = RWKV7ForCausalLM
