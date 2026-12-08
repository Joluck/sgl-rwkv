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
"""Recurrent attention backend for RWKV-7 backed by SGLang's MambaPool.

Manages per-request recurrent states in O(1) memory per sequence regardless of
context length:
  - ``conv[0]``: ``[pool_size, 2 * hidden_size, 1]`` holding both the
    Time-Mix (attention) token-shift state (``[:hidden_size]``) and the
    Channel-Mix (FFN) token-shift state (``[hidden_size:]``).
  - ``temporal``: ``[pool_size, num_heads // tp, head_dim, head_v_dim]`` in
    fp32 holding the WKV matrix state.

Supports:
  - Single-token decode with CUDA Graph capture/replay (zero host syncs).
  - Varlen prefill / extend with TensorCore DPLR chunking (chunk_size=64) and
    short-sequence fused recurrence.
  - Chunked prefill (resuming shift + WKV states when ``extend_prefix_lens > 0``).
  - Mixed prefill + decode batches.
  - MambaRadixCache prefix caching (prefill + decode state tracking).
"""

from __future__ import annotations

from typing import Optional

import torch

from sglang.kernels.ops.attention.fla.rwkv7 import (
    chunk_rwkv7_varlen,
    fused_recurrent_rwkv7_decode,
    fused_recurrent_rwkv7_varlen,
    rwkv7_add_ln_token_shift_mix1_decode,
    rwkv7_add_ln_token_shift_mix6_decode,
    rwkv7_token_shift_decode,
    rwkv7_token_shift_varlen,
)
from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
    track_mamba_states_if_needed,
)
from sglang.srt.layers.attention.hybrid_linear_attn_backend import MambaAttnBackendBase
from sglang.srt.layers.attention.mamba.mamba2_metadata import Mamba2Metadata
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.runtime_context import get_exec


class RWKV7AttnBackend(MambaAttnBackendBase):
    """Recurrent state backend for RWKV-7 layers."""

    needs_cpu_seq_lens: bool = False

    def __init__(self, model_runner: ModelRunner):
        super().__init__(model_runner)
        self.conv_states_shape = self.state_pool.mamba_cache.conv[0].shape
        self.hidden_size = model_runner.model_config.hidden_size

        if get_exec().mamba.enable_mamba_extra_buffer:
            assert self.conv_states_shape[-1] < self.mamba_chunk_size, (
                f"{self.conv_states_shape[-1]=} should be less than {self.mamba_chunk_size}"
            )
            assert get_exec().mamba.mamba_track_interval >= self.mamba_chunk_size, (
                f"mamba_track_interval ({get_exec().mamba.mamba_track_interval}) "
                f"must be >= mamba_chunk_size ({self.mamba_chunk_size})"
            )

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ):
        metadata = self._replay_metadata(
            forward_batch.batch_size,
            forward_batch.req_pool_indices,
            forward_batch.forward_mode,
            forward_batch.spec_info,
            forward_batch.seq_lens_cpu if not in_capture else None,
            num_padding=(
                0 if in_capture else getattr(forward_batch, "num_padding", None)
            ),
            in_capture=in_capture,
            mamba_track_indices=getattr(forward_batch, "mamba_track_indices", None),
            ragged_verify_layout=forward_batch.ragged_verify_layout,
        )
        spec_info = forward_batch.spec_info
        draft_token_num = spec_info.draft_token_num if spec_info is not None else 1
        self.forward_metadata = Mamba2Metadata.prepare_decode(
            metadata,
            forward_batch.seq_lens,
            is_target_verify=forward_batch.forward_mode.is_target_verify(),
            draft_token_num=draft_token_num,
        )
        assert self.forward_metadata.num_decodes == forward_batch.batch_size, (
            f"{self.forward_metadata.num_decodes=} != {forward_batch.batch_size=}"
        )

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        metadata = self._forward_metadata(forward_batch)
        m2 = Mamba2Metadata.prepare_mixed(
            metadata,
            self.mamba_chunk_size,
            forward_batch,
        )
        # Preserve lossless fp32 radix-tracking fields built by _forward_metadata.
        m2.track_chunk_idx = metadata.track_chunk_idx
        m2.track_ssm_h_batch_src = metadata.track_ssm_h_batch_src
        if m2.has_mamba_track_mask and m2.num_prefills > 0:
            mask_idx = metadata.mamba_track_mask_indices
            if mask_idx is None:
                mask_idx = forward_batch.mamba_track_mask[: m2.num_prefills].nonzero(
                    as_tuple=True
                )[0]
            m2.mamba_track_mask_indices = mask_idx
            m2.conv_states_mask_indices = forward_batch.mamba_track_indices[mask_idx]
        self.forward_metadata = m2

    def is_pure_decode(self) -> bool:
        """Return True when the current forward batch is single-token decode only."""
        metadata = self.forward_metadata
        return (
            isinstance(metadata, Mamba2Metadata)
            and metadata.num_prefills == 0
            and not metadata.is_target_verify
        )

    def add_ln_token_shift_mix6_decode(
        self,
        residual: torch.Tensor,
        prev_out: Optional[torch.Tensor],
        ln_weight: torch.Tensor,
        ln_bias: Optional[torch.Tensor],
        eps: float,
        layer_id: int,
        x_r: torch.Tensor,
        x_w: torch.Tensor,
        x_k: torch.Tensor,
        x_v: torch.Tensor,
        x_a: torch.Tensor,
        x_g: torch.Tensor,
    ):
        metadata = self.forward_metadata
        assert isinstance(metadata, Mamba2Metadata)
        conv_state = self.state_layer_cache(layer_id).conv[0]
        return rwkv7_add_ln_token_shift_mix6_decode(
            residual=residual,
            prev_out=prev_out,
            ln_weight=ln_weight,
            ln_bias=ln_bias,
            eps=eps,
            conv_state=conv_state,
            state_indices=metadata.mamba_cache_indices,
            state_offset=0,
            x_r=x_r,
            x_w=x_w,
            x_k=x_k,
            x_v=x_v,
            x_a=x_a,
            x_g=x_g,
        )

    def add_ln_token_shift_mix1_decode(
        self,
        residual: torch.Tensor,
        attn_out: torch.Tensor,
        ln_weight: torch.Tensor,
        ln_bias: Optional[torch.Tensor],
        eps: float,
        layer_id: int,
        ffn_x_k: torch.Tensor,
    ):
        metadata = self.forward_metadata
        assert isinstance(metadata, Mamba2Metadata)
        conv_state = self.state_layer_cache(layer_id).conv[0]
        return rwkv7_add_ln_token_shift_mix1_decode(
            residual=residual,
            attn_out=attn_out,
            ln_weight=ln_weight,
            ln_bias=ln_bias,
            eps=eps,
            conv_state=conv_state,
            state_indices=metadata.mamba_cache_indices,
            state_offset=self.hidden_size,
            ffn_x_k=ffn_x_k,
        )

    def token_shift(
        self,
        x: torch.Tensor,
        layer_id: int,
        state_offset: int,
        forward_batch: ForwardBatch,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute RWKV-7 token shift ``delta = prev - x`` and update conv_state.

        ``state_offset == 0`` selects the attention (Time-Mix) shift slot;
        ``state_offset == hidden_size`` selects the FFN (Channel-Mix) shift slot.
        """
        metadata = self.forward_metadata
        assert isinstance(metadata, Mamba2Metadata)
        assert not metadata.is_target_verify, (
            "RWKV-7 does not support speculative target_verify yet"
        )

        layer_cache = self.state_layer_cache(layer_id)
        conv_state = layer_cache.conv[0]  # [pool_size, 2 * hidden_size, 1]
        state_indices = metadata.mamba_cache_indices

        num_prefills = metadata.num_prefills
        num_prefill_tokens = metadata.num_prefill_tokens
        num_decodes = metadata.num_decodes

        # Fast path: pure decode (also used inside CUDA Graph capture/replay).
        if num_prefills == 0:
            res = rwkv7_token_shift_decode(
                x, conv_state, state_indices, state_offset
            )
            if out is not None:
                out.copy_(res)
                return out
            return res

        D = x.shape[1]
        num_actual_tokens = num_prefill_tokens + num_decodes
        delta = out if out is not None else torch.empty_like(x)
        if num_actual_tokens < delta.shape[0]:
            delta[num_actual_tokens:].zero_()

        # Prefill / extend portion
        mixed_metadata = metadata.mixed_metadata
        assert mixed_metadata is not None
        x_p = x[:num_prefill_tokens]
        state_indices_p = state_indices[:num_prefills]
        query_start_loc_p = metadata.query_start_loc[: num_prefills + 1]

        # Radix-cache prefill conv-state snapshot at the last tracked chunk boundary
        if (
            metadata.has_mamba_track_mask
            and metadata.track_conv_indices is not None
            and metadata.track_conv_indices.numel() > 0
        ):
            track_tok_idx = metadata.track_conv_indices.squeeze(-1)
            tracked_x = x_p[track_tok_idx].to(conv_state.dtype)
            conv_state[
                metadata.conv_states_mask_indices,
                state_offset : state_offset + D,
                0,
            ] = tracked_x

        delta[:num_prefill_tokens] = rwkv7_token_shift_varlen(
            x=x_p,
            conv_state=conv_state,
            state_indices=state_indices_p,
            query_start_loc=query_start_loc_p,
            seq_idx=mixed_metadata.seq_idx,
            has_initial_state=mixed_metadata.has_initial_states[:num_prefills],
            state_offset=state_offset,
        )

        # Decode portion (if mixed batch)
        if num_decodes > 0:
            x_d = x[num_prefill_tokens:num_actual_tokens]
            state_indices_d = state_indices[num_prefills : num_prefills + num_decodes]
            delta[num_prefill_tokens:num_actual_tokens] = rwkv7_token_shift_decode(
                x_d, conv_state, state_indices_d, state_offset
            )

        return delta

    def wkv(
        self,
        r: torch.Tensor,
        w: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        kk: torch.Tensor,
        a: torch.Tensor,
        layer_id: int,
        forward_batch: ForwardBatch,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute RWKV-7 WKV recurrence and update MambaPool temporal state in-place.

        Args:
            r, w, k, kk, a: ``[num_tokens, H_local, K]``
            v: ``[num_tokens, H_local, V]``
        Returns:
            o: ``[num_tokens, H_local, V]``
        """
        metadata = self.forward_metadata
        assert isinstance(metadata, Mamba2Metadata)
        assert not metadata.is_target_verify, (
            "RWKV-7 does not support speculative target_verify yet"
        )

        layer_cache = self.state_layer_cache(layer_id)
        ssm_states = layer_cache.temporal  # [pool_size, H_local, K, V]
        state_indices = metadata.mamba_cache_indices

        num_prefills = metadata.num_prefills
        num_prefill_tokens = metadata.num_prefill_tokens
        num_decodes = metadata.num_decodes

        # Fast path: pure decode (CUDA-Graph safe, zero host syncs).
        if num_prefills == 0:
            res = fused_recurrent_rwkv7_decode(
                r=r.contiguous(),
                w=w.contiguous(),
                k=k.contiguous(),
                v=v.contiguous(),
                kk=kk.contiguous(),
                a=a.contiguous(),
                ssm_states=ssm_states,
                state_indices=state_indices,
                scale=1.0,
            )
            if out is not None:
                out.copy_(res)
                return out
            return res

        num_actual_tokens = num_prefill_tokens + num_decodes
        o = out if out is not None else torch.empty_like(v)
        if num_actual_tokens < o.shape[0]:
            o[num_actual_tokens:].zero_()

        # Prefill / extend portion
        mixed_metadata = metadata.mixed_metadata
        assert mixed_metadata is not None
        state_indices_p = state_indices[:num_prefills]
        query_start_loc_p = metadata.query_start_loc[: num_prefills + 1]
        has_initial_states_p = mixed_metadata.has_initial_states[:num_prefills]

        r_p = r[:num_prefill_tokens].contiguous()
        w_p = w[:num_prefill_tokens].contiguous()
        k_p = k[:num_prefill_tokens].contiguous()
        v_p = v[:num_prefill_tokens].contiguous()
        kk_p = kk[:num_prefill_tokens].contiguous()
        a_p = a[:num_prefill_tokens].contiguous()

        need_unaligned_h = bool(
            metadata.has_mamba_track_mask
            and metadata.track_ssm_h_src is not None
            and metadata.track_ssm_h_src.numel() > 0
        )
        max_seq_len = (
            max(mixed_metadata.extend_seq_lens_cpu)
            if mixed_metadata.extend_seq_lens_cpu
            else num_prefill_tokens
        )

        if max_seq_len >= self.mamba_chunk_size or need_unaligned_h:
            track_chunk_idx = metadata.track_chunk_idx if need_unaligned_h else None
            o_p, h, h_track_buf = chunk_rwkv7_varlen(
                r=r_p,
                w=w_p,
                k=k_p,
                v=v_p,
                kk=kk_p,
                a=a_p,
                ssm_states=ssm_states,
                state_indices=state_indices_p,
                query_start_loc=query_start_loc_p,
                has_initial_state=has_initial_states_p,
                chunk_size=self.mamba_chunk_size,
                scale=1.0,
                track_chunk_idx=track_chunk_idx,
            )
        else:
            o_p = fused_recurrent_rwkv7_varlen(
                r=r_p,
                w=w_p,
                k=k_p,
                v=v_p,
                kk=kk_p,
                a=a_p,
                ssm_states=ssm_states,
                state_indices=state_indices_p,
                query_start_loc=query_start_loc_p,
                has_initial_state=has_initial_states_p,
                scale=1.0,
            )
            h = None
            h_track_buf = None

        o[:num_prefill_tokens] = o_p

        if metadata.has_mamba_track_mask:
            self._track_mamba_state_extend(
                forward_batch,
                h,
                ssm_states,
                metadata,
                h_track_buf=h_track_buf,
            )

        # Decode portion (if mixed batch)
        if num_decodes > 0:
            state_indices_d = state_indices[num_prefills : num_prefills + num_decodes]
            o[num_prefill_tokens:num_actual_tokens] = fused_recurrent_rwkv7_decode(
                r=r[num_prefill_tokens:num_actual_tokens].contiguous(),
                w=w[num_prefill_tokens:num_actual_tokens].contiguous(),
                k=k[num_prefill_tokens:num_actual_tokens].contiguous(),
                v=v[num_prefill_tokens:num_actual_tokens].contiguous(),
                kk=kk[num_prefill_tokens:num_actual_tokens].contiguous(),
                a=a[num_prefill_tokens:num_actual_tokens].contiguous(),
                ssm_states=ssm_states,
                state_indices=state_indices_d,
                scale=1.0,
            )

        return o

    def track_decode_state(
        self, layer_id: int, forward_batch: ForwardBatch
    ) -> None:
        """Snapshot decode conv (attn + ffn shift) and WKV states after FFN completes."""
        if forward_batch.mamba_track_mask is None:
            return
        metadata = self.forward_metadata
        assert isinstance(metadata, Mamba2Metadata)
        num_decodes = metadata.num_decodes
        if num_decodes == 0:
            return

        layer_cache = self.state_layer_cache(layer_id)
        if metadata.num_prefills == 0:
            self._track_mamba_state_decode(
                forward_batch,
                layer_cache.conv[0],
                layer_cache.temporal,
                metadata.mamba_cache_indices,
                layer_id=layer_id,
            )
        else:
            track_mamba_states_if_needed(
                layer_cache.conv[0],
                layer_cache.temporal,
                metadata.mamba_cache_indices[-num_decodes:],
                forward_batch.mamba_track_mask[-num_decodes:],
                metadata.mamba_track_indices[-num_decodes:],
                num_decodes,
                check_freed_slots=self.enable_unified_memory,
            )

    def forward_decode(self, *args, **kwargs):
        raise NotImplementedError(
            "RWKV7AttnBackend exposes token_shift/wkv/track_decode_state directly."
        )

    def forward_extend(self, *args, **kwargs):
        raise NotImplementedError(
            "RWKV7AttnBackend exposes token_shift/wkv/track_decode_state directly."
        )
