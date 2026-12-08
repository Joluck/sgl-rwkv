"""Unit tests for RWKV-7 config, weight loading, and Triton recurrent kernels.

Run: python3 test/srt/models/test_rwkv7.py
"""

import unittest

import torch
import torch.nn.functional as F

from sglang.srt.configs.linear_attn_model_registry import get_linear_attn_config
from sglang.srt.configs.rwkv7 import RWKV7Config


def _ref_wkv(r, w, k, v, kk, a, initial_state=None, cu_seqlens=None):
    """Pure PyTorch float32 reference WKV recurrence matching HF modeling_rwkv7."""
    T, H, K = r.shape
    V = v.shape[-1]
    out_dtype = v.dtype
    r, w, k, v, kk, a = (t.float() for t in (r, w, k, v, kk, a))
    if cu_seqlens is None:
        cu_seqlens = torch.tensor([0, T], dtype=torch.int64, device=r.device)
    lengths = [int(x) for x in cu_seqlens]
    output = torch.empty(T, H, V, device=r.device, dtype=torch.float32)
    finals = []
    for seq_idx in range(len(lengths) - 1):
        bos, eos = lengths[seq_idx], lengths[seq_idx + 1]
        state = (
            initial_state[seq_idx].float().clone()
            if initial_state is not None
            else r.new_zeros((H, K, V), dtype=torch.float32)
        )
        for t in range(bos, eos):
            sa = torch.einsum("hji,hj->hi", state, kk[t])
            state = (
                state * torch.exp(w[t]).unsqueeze(-1)
                - (kk[t] * a[t]).unsqueeze(-1) * sa.unsqueeze(-2)
                + k[t].unsqueeze(-1) * v[t].unsqueeze(-2)
            )
            output[t] = torch.einsum("hji,hj->hi", state, r[t])
        finals.append(state)
    return output.to(out_dtype), torch.stack(finals)


class TestRWKV7Config(unittest.TestCase):
    def test_config_defaults_and_registry(self):
        cfg = RWKV7Config(
            hidden_size=2560,
            num_hidden_layers=32,
            head_dim=64,
            num_heads=40,
            vocab_size=65536,
        )
        self.assertEqual(cfg.model_type, "rwkv7_hf")
        self.assertEqual(cfg.full_attention_layer_ids, [])
        self.assertEqual(cfg.linear_layer_ids, list(range(32)))
        spec_res = get_linear_attn_config(cfg)
        self.assertIsNotNone(spec_res)
        spec, matched = spec_res
        self.assertIs(matched, cfg)
        self.assertIn("RWKV7ForCausalLM", spec.arch_names)
        self.assertTrue(spec.uses_mamba_radix_cache)
        self.assertTrue(spec.support_mamba_cache_extra_buffer)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Triton kernels")
class TestRWKV7TritonKernels(unittest.TestCase):
    def test_chunk_and_recurrent_match_reference(self):
        from sglang.kernels.ops.attention.fla.rwkv7 import (
            chunk_rwkv7_varlen,
            fused_recurrent_rwkv7_decode,
            fused_recurrent_rwkv7_varlen,
            rwkv7_token_shift_decode,
            rwkv7_token_shift_varlen,
        )

        torch.manual_seed(0)
        device = "cuda"
        dtype = torch.bfloat16
        H, K, V, D = 8, 64, 64, 512
        lens = [1, 17, 64, 150]
        cu = torch.tensor([0, 1, 18, 82, 232], dtype=torch.int32, device=device)
        seq_idx = torch.repeat_interleave(
            torch.arange(4, dtype=torch.int32, device=device),
            torch.tensor(lens, device=device),
        )
        T_tot = sum(lens)

        # Token shift varlen + decode + padding slot (-1)
        x = torch.randn(T_tot, D, device=device, dtype=dtype)
        conv_pool = torch.randn(12, 2 * D, 1, device=device, dtype=dtype)
        slots = torch.tensor([3, 7, 1, 9], dtype=torch.int32, device=device)
        has_init = torch.tensor([False, True, False, True], dtype=torch.bool, device=device)
        for offset in (0, D):
            init_prev = torch.stack(
                [
                    conv_pool[slots[i], offset : offset + D, 0].clone()
                    if has_init[i]
                    else torch.zeros(D, device=device, dtype=dtype)
                    for i in range(4)
                ]
            )
            delta = rwkv7_token_shift_varlen(
                x, conv_pool, slots, cu, seq_idx, has_init, offset
            )
            for i in range(4):
                bos, eos = int(cu[i]), int(cu[i + 1])
                expected_prev = (
                    torch.cat([init_prev[i : i + 1], x[bos : eos - 1]], dim=0)
                    if eos - bos > 1
                    else init_prev[i : i + 1]
                )
                torch.testing.assert_close(delta[bos:eos], expected_prev - x[bos:eos])
                torch.testing.assert_close(
                    conv_pool[slots[i], offset : offset + D, 0], x[eos - 1]
                )

            x_dec = torch.randn(5, D, device=device, dtype=dtype)
            dec_slots = torch.tensor([3, 7, 1, 9, -1], dtype=torch.int32, device=device)
            prev_last = torch.stack([x[int(cu[i + 1]) - 1] for i in range(4)])
            delta_dec = rwkv7_token_shift_decode(x_dec, conv_pool, dec_slots, offset)
            torch.testing.assert_close(delta_dec[:4], prev_last - x_dec[:4])
            torch.testing.assert_close(delta_dec[4], torch.zeros(D, device=device, dtype=dtype))

        # WKV varlen chunk vs recurrent vs reference
        r = torch.randn(T_tot, H, K, device=device, dtype=dtype) * 0.2
        w = -0.6065306597126334 * torch.sigmoid(
            torch.randn(T_tot, H, K, device=device, dtype=dtype)
        )
        k = torch.randn(T_tot, H, K, device=device, dtype=dtype) * 0.2
        v = torch.randn(T_tot, H, V, device=device, dtype=dtype) * 0.2
        kk = F.normalize(torch.randn(T_tot, H, K, device=device, dtype=dtype), dim=-1, p=2.0)
        a = torch.sigmoid(torch.randn(T_tot, H, K, device=device, dtype=dtype))

        pool_chunk = torch.randn(12, H, K, V, device=device, dtype=torch.float32) * 0.1
        pool_rec = pool_chunk.clone()
        init_ref = torch.stack(
            [
                pool_chunk[slots[i]].clone()
                if has_init[i]
                else torch.zeros(H, K, V, device=device, dtype=torch.float32)
                for i in range(4)
            ]
        )
        ref_o, ref_final = _ref_wkv(r, w, k, v, kk, a, initial_state=init_ref, cu_seqlens=cu)

        o_rec = fused_recurrent_rwkv7_varlen(r, w, k, v, kk, a, pool_rec, slots, cu, has_init)
        torch.testing.assert_close(o_rec, ref_o, atol=5e-3, rtol=5e-3)
        for i in range(4):
            torch.testing.assert_close(pool_rec[slots[i]], ref_final[i], atol=5e-3, rtol=5e-3)

        track_idx = torch.tensor([-1, -1, -1, 2], dtype=torch.int32, device=device)
        o_chunk, _, h_track = chunk_rwkv7_varlen(
            r, w, k, v, kk, a, pool_chunk, slots, cu, has_init, chunk_size=64, track_chunk_idx=track_idx
        )
        torch.testing.assert_close(o_chunk, ref_o, atol=2e-2, rtol=2e-2)
        for i in range(4):
            torch.testing.assert_close(pool_chunk[slots[i]], ref_final[i], atol=2e-2, rtol=2e-2)

        # Decode step + padding row (-1)
        r_d = torch.randn(5, H, K, device=device, dtype=dtype) * 0.2
        w_d = -0.6065306597126334 * torch.sigmoid(
            torch.randn(5, H, K, device=device, dtype=dtype)
        )
        k_d = torch.randn(5, H, K, device=device, dtype=dtype) * 0.2
        v_d = torch.randn(5, H, V, device=device, dtype=dtype) * 0.2
        kk_d = F.normalize(torch.randn(5, H, K, device=device, dtype=dtype), dim=-1, p=2.0)
        a_d = torch.sigmoid(torch.randn(5, H, K, device=device, dtype=dtype))
        dec_slots = torch.tensor([3, 7, 1, 9, -1], dtype=torch.int32, device=device)
        o_dec = fused_recurrent_rwkv7_decode(r_d, w_d, k_d, v_d, kk_d, a_d, pool_rec, dec_slots)
        torch.testing.assert_close(o_dec[4], torch.zeros(H, V, device=device, dtype=dtype))

        ref_dec_o, ref_dec_final = _ref_wkv(
            r_d[:4], w_d[:4], k_d[:4], v_d[:4], kk_d[:4], a_d[:4],
            initial_state=ref_final,
            cu_seqlens=torch.arange(5, dtype=torch.int32, device=device),
        )
        torch.testing.assert_close(o_dec[:4], ref_dec_o, atol=5e-3, rtol=5e-3)
        for i in range(4):
            torch.testing.assert_close(pool_rec[slots[i]], ref_dec_final[i], atol=5e-3, rtol=5e-3)


if __name__ == "__main__":
    unittest.main()
