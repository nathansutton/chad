"""The Qwen4 GGUF loader's pure parts: names, row ranges, the split file, BF16 reads,
and mlx_gguf's CPU fallback. The whole-model check against llama.cpp runs on real
weights (spikes/qwen4-mlx/parity.py)."""

import numpy as np
import pytest

from chad import gguf_pack, gguf_qwen4

gguf = pytest.importorskip("gguf")


def _geometry(**kw) -> gguf_qwen4.Geometry:
    base = dict(
        n_layers=4, hidden=64, n_heads=4, n_kv_heads=1, head_dim=32, k_heads=2, v_heads=4,
        k_head_dim=16, v_head_dim=16, conv_kernel=4,
        layer_types=("linear_attention",) * 3 + ("full_attention",),
        rope_theta=1e7, rope_sections=(11, 11, 10, 0), rope_dims=8, rms_eps=1e-6,
        context=4096, vocab=128, eos=7, experts=8, experts_used=2, expert_ff=32,
        shared_ff=32, hc=4, hc_rank=16, idx_heads=2, idx_head_dim=16, idx_budget=64,
        idx_ratio=4, ple_layers=(1,), ngram=3, heads_per_ngram=2, ple_conv_kernel=4,
        ple_eos=5, ple_row_dim=16, ple_multipliers=(3, 5, 7), ple_offsets=(0, 11, 24, 41),
        ple_sizes=(11, 13, 17, 19))
    base.update(kw)
    return gguf_qwen4.Geometry(**base)  # type: ignore[arg-type]


# Every per-layer name in Unsloth's Qwen4-35B-A3B GGUF (UD-Q4_K_XL and UD-IQ2_M).
_LAYER_NAMES = [
    "attn_k.weight", "attn_k_norm.weight", "attn_output.weight", "attn_q.weight",
    "attn_q_norm.weight", "attn_qkv_gate.weight", "attn_v.weight", "ffn_down_exps.weight",
    "ffn_down_shexp.weight", "ffn_gate_exps.weight", "ffn_gate_inp.weight",
    "ffn_gate_inp_shexp.weight", "ffn_gate_shexp.weight", "ffn_up_exps.weight",
    "ffn_up_shexp.weight", "hc_attn_down_inject.weight", "hc_attn_norm.weight",
    "hc_attn_up.weight", "hc_ffn_down_inject.weight", "hc_ffn_norm.weight",
    "hc_ffn_up.weight", "indexer.k_norm.weight", "indexer.k_proj.weight",
    "indexer.q_norm.weight", "indexer.q_proj.weight", "ple_conv1d.weight", "ple_key.weight",
    "ple_norm_conv.weight", "ple_norm_key.weight", "ple_norm_query.weight",
    "ple_value.weight", "ssm_a", "ssm_beta_alpha.weight", "ssm_conv1d.weight",
    "ssm_dt.bias", "ssm_norm.weight", "ssm_out.weight",
]
_NEXTN = ["nextn.eh_proj.weight", "nextn.enorm.weight", "nextn.hc_head_down.weight",
          "nextn.hc_head_norm.weight", "nextn.hc_head_up.weight", "nextn.hnorm.weight"]
_GLOBALS = ["token_embd.weight", "output.weight", "output_hc_down.weight",
            "output_hc_norm.weight", "output_hc_up.weight", "per_layer_token_embd.weight"]


def test_every_tensor_of_the_real_file_places_and_mtp_is_skipped():
    g = _geometry()
    paths = set()
    for name in _LAYER_NAMES:
        parts = gguf_qwen4.place(f"blk.2.{name}", g)
        assert parts is not None
        paths.update(p.path for p in parts)
    for name in _GLOBALS:
        assert gguf_qwen4.place(name, g) is not None
    for name in _LAYER_NAMES + _NEXTN:
        assert gguf_qwen4.place(f"blk.{g.n_layers}.{name}", g) is None
    # Each merged tensor fills both of its halves.
    assert {"model.layers.2.linear_attn.in_proj_qkv", "model.layers.2.linear_attn.in_proj_z",
            "model.layers.2.linear_attn.in_proj_b",
            "model.layers.2.linear_attn.in_proj_a"} <= paths


def test_an_unknown_tensor_raises_instead_of_dropping():
    with pytest.raises(ValueError, match="unmapped"):
        gguf_qwen4.place("blk.0.mystery.weight", _geometry())


def test_merged_rows_split_where_the_converter_joined_them():
    g = _geometry()
    conv_dim = 2 * g.k_heads * g.k_head_dim + g.v_heads * g.v_head_dim
    qkv, z = gguf_qwen4.place("blk.0.attn_qkv_gate.weight", g) or ()
    total = conv_dim + g.v_heads * g.v_head_dim
    assert qkv.rows is not None and z.rows is not None
    assert gguf_qwen4._row_bound(qkv.rows[1], g, total) == conv_dim
    assert gguf_qwen4._row_bound(z.rows[0], g, total) == conv_dim
    assert gguf_qwen4._row_bound(z.rows[1], g, total) == total
    b, a = gguf_qwen4.place("blk.0.ssm_beta_alpha.weight", g) or ()
    assert b.path.endswith("in_proj_b") and a.path.endswith("in_proj_a")
    assert b.rows is not None and gguf_qwen4._row_bound(b.rows[1], g, 2 * g.v_heads) == g.v_heads


def test_value_heads_reuse_the_27b_permutation():
    """The converter tiles Qwen4's value heads exactly as it does the 27B's, so
    gguf_pack's permutations, which read only the head fields, apply to this
    geometry."""
    g = _geometry()
    order = gguf_pack.v_head_order(g, 1)  # type: ignore[arg-type]
    per_k = g.v_heads // g.k_heads
    tiled = np.arange(g.v_heads).reshape(per_k, g.k_heads).T.reshape(-1)
    assert np.array_equal(order, tiled)


def test_text_config_counts_ple_layers_from_one_and_keeps_both_eos():
    cfg = gguf_qwen4.text_config(_geometry())
    assert cfg["ple_layer_ids"] == [2]
    assert cfg["eos_token_id"] == [5, 7]        # the n-gram reset id first
    assert cfg["ple_embed_dim"] == 4 * 16
    assert cfg["rope_parameters"]["mrope_section"] == [11, 11, 10]
    assert cfg["rope_parameters"]["partial_rotary_factor"] == 8 / 32


def test_table_path_names_the_second_split():
    assert gguf_qwen4.table_path("/m/Q-UD-IQ2_M-00001-of-00002.gguf") == \
        "/m/Q-UD-IQ2_M-00002-of-00002.gguf"
    with pytest.raises(ValueError, match="split"):
        gguf_qwen4.table_path("/m/single.gguf")


def test_bf16_rows_decode_to_the_stored_floats():
    class T:
        pass
    v = np.array([[1.5, -2.0, 0.25], [3.0, 0.0, -0.125]], dtype=np.float32)
    t = T()
    t.data = (v.view(np.uint32) >> 16).astype(np.uint16).view(np.uint8)
    t.shape = (3, 2)        # GGUF order: columns first
    assert np.array_equal(gguf_qwen4._bf16_rows(t), v)


def test_cpu_fallback_matches_the_numpy_reference():
    mx = pytest.importorskip("mlx.core")
    from chad import mlx_gguf
    if mx.metal.is_available():
        pytest.skip("the CPU fallback runs only without Metal")
    rng = np.random.default_rng(0)
    q8 = gguf.GGMLQuantizationType.Q8_0
    raw = gguf.quants.quantize(rng.standard_normal((16, 64)).astype(np.float32), q8)
    x = rng.standard_normal((5, 64)).astype(np.float32)
    ref = x @ gguf.quants.dequantize(raw, q8).reshape(16, 64).T
    out = np.asarray(mlx_gguf.matmul(mx.array(x), mx.array(raw), int(q8), 64))
    assert np.allclose(out, ref, atol=1e-4)
