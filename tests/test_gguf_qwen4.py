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
    return gguf_qwen4.Geometry(**base)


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
    # With an MTP block in the header, the block after the layers is the drafter.
    import dataclasses
    drafting = dataclasses.replace(g, n_mtp=1)
    mtp_paths = set()
    for name in _LAYER_NAMES + _NEXTN:
        parts = gguf_qwen4.place(f"blk.{g.n_layers}.{name}", drafting)
        assert parts is not None, name
        mtp_paths.update(p.path for p in parts)
        assert gguf_qwen4.place(f"blk.{g.n_layers + 1}.{name}", drafting) is None
    assert all(p.startswith("model.mtp.") for p in mtp_paths)
    assert {"model.mtp.eh_proj", "model.mtp.enorm", "model.mtp.hnorm", "model.mtp.head.hc_norm",
            "model.mtp.block.self_attn.q_proj", "model.mtp.block.mlp.switch_mlp.down_proj",
            "model.mtp.block.attn_hyper_connection.input_mix_weight_down"} <= mtp_paths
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
    order = gguf_pack.v_head_order(g, 1)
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


# ---------------------------------------------------------------- model directory

def _write_header_pair(tmp_path, g: gguf_qwen4.Geometry) -> str:
    """A Qwen4 GGUF split pair with a full header and a token table, nothing else:
    what `materialize()` reads. Returns the first split's path."""
    a = "qwen4exp."
    first = str(tmp_path / "q-00001-of-00002.gguf")
    wr = gguf.GGUFWriter(first, "qwen4exp")
    for key, v in {
        "block_count": g.n_layers + 1, "nextn_predict_layers": 1,
        "context_length": g.context, "embedding_length": g.hidden,
        "attention.head_count": g.n_heads, "attention.head_count_kv": g.n_kv_heads,
        "attention.key_length": g.head_dim, "ssm.conv_kernel": g.conv_kernel,
        "ssm.state_size": g.k_head_dim, "ssm.group_count": g.k_heads,
        "ssm.time_step_rank": g.v_heads, "ssm.inner_size": g.v_heads * g.v_head_dim,
        "rope.dimension_count": g.rope_dims, "expert_count": g.experts,
        "expert_used_count": g.experts_used, "expert_feed_forward_length": g.expert_ff,
        "expert_shared_feed_forward_length": g.shared_ff, "hyper_connection.count": g.hc,
        "hyper_connection.low_rank": g.hc_rank, "attention.indexer.head_count": g.idx_heads,
        "attention.indexer.key_length": g.idx_head_dim, "attention.indexer.top_k": g.idx_budget,
        "ple.ngram_size": g.ngram, "ple.heads_per_ngram": g.heads_per_ngram,
        "ple.conv_kernel": g.ple_conv_kernel, "ple.eos_token_id": g.ple_eos,
        "embedding_length_per_layer_input": g.ple_row_dim,
    }.items():
        wr.add_uint32(a + key, v)
    wr.add_float32(a + "rope.freq_base", g.rope_theta)
    wr.add_float32(a + "attention.layer_norm_rms_epsilon", g.rms_eps)
    wr.add_array(a + "rope.dimension_sections", list(g.rope_sections))
    wr.add_array(a + "attention.recurrent_layers",
                 [t == "linear_attention" for t in g.layer_types] + [False])
    wr.add_array(a + "attention.compress_ratios",
                 [0 if t == "linear_attention" else g.idx_ratio for t in g.layer_types]
                 + [g.idx_ratio])
    for key, v in (("ple.layers", g.ple_layers), ("ple.layer_multipliers", g.ple_multipliers),
                   ("ple.head_offsets", g.ple_offsets), ("ple.head_vocab_sizes", g.ple_sizes)):
        wr.add_array(a + key, list(v))
    wr.add_uint32("tokenizer.ggml.eos_token_id", g.eos)
    wr.add_tensor("token_embd.weight", np.zeros((g.vocab, g.hidden), dtype=np.float32))
    wr.write_header_to_file()
    wr.write_kv_data_to_file()
    wr.write_tensors_to_file()
    wr.close()
    (tmp_path / "q-00002-of-00002.gguf").write_bytes(b"table")
    return first


@pytest.fixture
def donor(tmp_path):
    d = tmp_path / "donor"
    d.mkdir()
    for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        (d / f).write_text("{}")
    return str(d)


def test_header_reads_back_and_the_mtp_block_is_not_a_layer(tmp_path):
    g = _geometry()
    path = _write_header_pair(tmp_path, g)
    import dataclasses
    # Header floats are float32; the file's last block is its MTP block.
    want = dataclasses.replace(g, rms_eps=float(np.float32(g.rms_eps)), n_mtp=1)
    assert gguf_qwen4.read_geometry(gguf.GGUFReader(path)) == want
    assert gguf_qwen4.is_qwen4_file(path)


def test_gguf_pack_routes_a_qwen4_file_to_its_own_directory(tmp_path, donor):
    path = _write_header_pair(tmp_path, _geometry())
    out = gguf_pack.materialize(path, cache_root=str(tmp_path / "cache"), donor_dir=donor)
    import json
    cfg = json.loads((tmp_path / "cache" / out.split("/")[-1] / "config.json").read_text())
    assert gguf_qwen4.is_pack(cfg) and not gguf_pack.is_gguf_pack(cfg)
    assert cfg["model_type"] == "qwen4_moe"
    assert cfg["eos_token_id"] == [7, 5]
    assert cfg["chad_gguf_qwen4"]["table"]["file"].endswith("q-00002-of-00002.gguf")
    for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        assert (tmp_path / "cache" / out.split("/")[-1] / f).is_file()
    # Built once: the second call returns the same directory.
    assert gguf_pack.materialize(path, cache_root=str(tmp_path / "cache"), donor_dir=donor) == out


def test_a_replaced_table_gets_its_own_directory(tmp_path, donor):
    import os
    path = _write_header_pair(tmp_path, _geometry())
    a = gguf_qwen4.materialize(path, cache_root=str(tmp_path / "c"), donor_dir=donor)
    table = tmp_path / "q-00002-of-00002.gguf"
    table.write_bytes(b"another table")
    os.utime(table, ns=(1, 1))
    b = gguf_qwen4.materialize(path, cache_root=str(tmp_path / "c"), donor_dir=donor)
    assert a != b


def test_an_effort_the_template_rejects_falls_back_to_its_default():
    from types import SimpleNamespace

    from chad.agent import Agent
    engine = SimpleNamespace(reasoning_effort_default=None,
                             reasoning_efforts=gguf_qwen4.REASONING_EFFORTS)
    agent = SimpleNamespace(reasoning_effort="medium", engine=engine, thinking=True,
                            _effort_warned=False)
    assert Agent._template_extra(agent) == {}
    agent.reasoning_effort = "low"
    assert Agent._template_extra(agent) == {"reasoning_effort": "low"}
    # A model whose loader names no levels passes any setting through, as before.
    agent.engine = SimpleNamespace(reasoning_effort_default=None, reasoning_efforts=None)
    agent.reasoning_effort = "medium"
    assert Agent._template_extra(agent) == {"reasoning_effort": "medium"}


def test_effort_follows_thinking_on_qwen4():
    """The Qwen4 template raises on enable_thinking=False with an effort, and on
    enable_thinking=True with `off`: neither may reach it."""
    from types import SimpleNamespace

    from chad.agent import Agent
    engine = SimpleNamespace(reasoning_effort_default=None,
                             reasoning_efforts=gguf_qwen4.REASONING_EFFORTS)
    agent = SimpleNamespace(reasoning_effort="xhigh", engine=engine, thinking=True,
                            _effort_warned=False)
    assert Agent._template_extra(agent) == {"reasoning_effort": "xhigh"}
    assert Agent._template_extra(agent, False) == {}
    agent.reasoning_effort = "off"
    assert Agent._template_extra(agent) == {}
    agent.thinking = False
    assert Agent._template_extra(agent) == {}


# ---------------------------------------------------------------- expert projections

def _switch_pair(rng, experts: int, out_dims: int, in_dims: int):
    """(GGUFSwitchLinear, its float weights `[experts, out, in]`) over random Q8_0
    blocks."""
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm.models.qwen4_exp")
    q8 = gguf.GGMLQuantizationType.Q8_0
    w = rng.standard_normal((experts * out_dims, in_dims)).astype(np.float32)
    raw = gguf.quants.quantize(w, q8)
    dense = gguf.quants.dequantize(raw, q8).reshape(experts, out_dims, in_dims)
    switch_cls, _ = gguf_qwen4._module_classes()
    return switch_cls(mx.array(raw.reshape(experts, out_dims, -1)), int(q8), in_dims), dense


@pytest.mark.parametrize("tokens,dense_only", [(1, False), (2, False), (1, True),
                                               (5, False), (40, False)])
def test_expert_mlp_matches_the_float_experts(monkeypatch, tokens, dense_only):
    """mlx-lm's SwitchGLU over GGUF blocks against the same experts as floats: one
    token (the block kernel, gate/up sharing an input and down one per pick), two
    (the block kernel with an input per pick everywhere), more (the routed experts
    expanded; from 8 tokens on mlx-lm sorts the picks first), and the switch that
    forces the expanded path."""
    mx = pytest.importorskip("mlx.core")
    moe = pytest.importorskip("mlx_lm.layers.moe")
    if dense_only:
        monkeypatch.setenv("CHAD_QWEN4_DENSE_EXPERTS", "1")
    rng = np.random.default_rng(tokens)
    experts, top_k, hidden, ff = 16, 8, 128, 128
    glu = moe.SwitchGLU(hidden, ff, experts)
    floats = {}
    glu.gate_proj, floats["gate_proj"] = _switch_pair(rng, experts, ff, hidden)
    glu.up_proj, floats["up_proj"] = _switch_pair(rng, experts, ff, hidden)
    glu.down_proj, floats["down_proj"] = _switch_pair(rng, experts, hidden, ff)
    x = rng.standard_normal((1, tokens, hidden)).astype(np.float32)
    idx = np.stack([rng.permutation(experts)[:top_k] for _ in range(tokens)])[None]

    out = np.asarray(glu(mx.array(x), mx.array(idx.astype(np.uint32))))

    def silu(v):
        return v / (1 + np.exp(-v))
    want = np.zeros((1, tokens, top_k, hidden), dtype=np.float32)
    for t in range(tokens):
        for j, e in enumerate(idx[0, t]):
            h = silu(floats["gate_proj"][e] @ x[0, t]) * (floats["up_proj"][e] @ x[0, t])
            want[0, t, j] = floats["down_proj"][e] @ h
    assert out.shape == want.shape
    # Measured against the outputs' own scale. The batched Metal kernel accumulates in
    # half precision, whose step is 1-4 at these magnitudes (macOS CI: 2.04 off at
    # 16 picks), so a fixed absolute bound fails on rounding; a wrong expert or row is
    # off by the whole scale.
    scale = float(want.std())
    assert scale > 50, scale
    worst = float(np.abs(out - want).max())
    assert worst < 0.02 * scale, (worst, scale)
