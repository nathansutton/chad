"""Loader for llama.cpp GGUF checkpoints of Qwen4-35B-A3B (`qwen4exp`), into mlx-lm's
`qwen4_exp` model.

The same idea as `gguf_pack` (the Qwen3.8-27B loader): every quantized tensor stays in
its GGUF blocks and runs through chad's own decoders (`mlx_gguf`), so resident memory
is the file's size and Unsloth's i-quants keep their quality. What differs is the
model, which adds four things to the 27B's gated delta net:

* a 256-expert MoE (8 routed + 1 shared expert). The experts load as
  `GGUFSwitchLinear`: one uint8 `[experts, out, row_bytes]` buffer per projection,
  decoded only for the experts a batch routes to.
* hyper-connections (4 residual streams) in place of the layer norms. llama.cpp's
  converter merges the mix-down and the inject rows into one `hc_*_down_inject`
  tensor; mlx-lm merges the same two in the same order, so it loads as stored.
* QSA sparse attention, whose indexer llama.cpp stores as two projections
  (`indexer.q_proj`, `indexer.k_proj`, in BF16) where mlx-lm has one.
* the PLE n-gram table: 16 heads of ~10M rows of 128 values (11.5 GB as IQ4_NL), in
  the file's second split. It is never loaded: `GGUFNGramTable` memory-maps it and
  copies out the 16 rows a token hashes to, so the table costs page cache, not
  wired GPU memory.

The converter changes it shares with the 27B, undone the same way (see `gguf_pack`):
value heads stored tiled rather than grouped (rows of `in_proj_qkv`, `in_proj_z`,
`in_proj_a`, `in_proj_b`, `A_log`, `dt_bias` and the conv kernel; the input columns
of `out_proj` through an activation gather), `A_log` stored as `-exp(A_log)`, the
conv kernel squeezed, and the `1 + w` already folded into every norm except the
deltanet's gated one, which is mlx-lm's own convention.

The MTP block (the last `blk.N`) is not read yet.

The default file is Unsloth's UD-IQ2_M, fetched from their repo as it is: two splits,
the model (15.1 GB) and the n-gram table (11.5 GB, the same file for every quant).
"""

import contextlib
import hashlib
import json
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Iterable, Iterator, Optional, cast

from . import gguf_pack
from .diag import log

if TYPE_CHECKING:  # mlx is imported lazily inside the functions so the module loads on Linux
    from concurrent.futures import ThreadPoolExecutor

    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np

_ARCH = "qwen4exp"
# The per-layer n-gram table, alone in the file's second split.
_PLE_TABLE = "per_layer_token_embd.weight"

# The tokenizer and chat template: Qwen's `tokenizer-compat/` (tokenizer.json + jinja),
# which renders the same text as Qwen's reference encoder. The reference tokenizer
# itself is remote code (tiktoken); the compat one differs only where message content
# spells a control token, which every Qwen chad has shipped already shares.
TOKENIZER_DONOR = "Qwen/Qwen4-35B-A3B"
_DONOR_SUBFOLDER = "tokenizer-compat"
_TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
# The template's own default (high) is the one chad keeps: None passes no effort.
REASONING_EFFORT_DEFAULT: Optional[str] = None
# The levels the template accepts; it raises a TemplateError on any other (the 27B's
# `medium` included).
REASONING_EFFORTS = ("off", "low", "high", "xhigh")

# Bump when what `materialize()` writes changes; it is part of the directory's name.
_SCHEMA = 2
# The config field counting the file's MTP blocks (0 or 1).
CONFIG_MTP = "chad_mtp_blocks"
# The config field that marks a directory `materialize()` built, holding the stamp.
_CONFIG_FIELD = "chad_gguf_qwen4"

HUB_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
# The n-gram table split, identical across quants (one sha256 on the hub).
TABLE_GB = 11.5
# First-split sizes for the disk preflight and the consent line; another file is
# sized by the hub.
_HUB_GB = {"Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf": 11.9,
           "Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf": 13.0,
           "Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf": 14.0,
           "Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf": 15.1,
           "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf": 24.7}


def hub_file(quant: str = "UD-IQ2_M") -> str:
    """The hub spec (`owner/repo/path.gguf`) of Unsloth's first split for `quant`."""
    return f"{HUB_REPO}/{quant}/Qwen4-35B-A3B-{quant}-00001-of-00002.gguf"


def is_hub_spec(spec: str) -> bool:
    """True when `spec` names a GGUF in the Qwen4 repo: the hub functions below then
    apply instead of `gguf_pack`'s (two splits and a tokenizer, no drafter sidecar)."""
    hub = gguf_pack.hub_spec(spec)
    return hub is not None and hub[0] == HUB_REPO


def hub_cached(spec: str, cached: Callable[[str, str], Optional[str]]) -> bool:
    """True when both splits of the hub GGUF `spec` names and the tokenizer files are
    in the HF cache."""
    hub = gguf_pack.hub_spec(spec)
    if hub is None:
        return False
    try:
        table = table_path(hub[1])
    except ValueError:
        return False
    return (cached(hub[0], hub[1]) is not None and cached(hub[0], table) is not None
            and all(cached(TOKENIZER_DONOR, f"{_DONOR_SUBFOLDER}/{f}") is not None
                    for f in _TOKENIZER_FILES))


def fetch_hub(spec: str) -> str:
    """Download both splits of the hub GGUF `spec` names and the tokenizer files
    (resumable, progress on stderr); returns the first split's local path."""
    from huggingface_hub import hf_hub_download, snapshot_download
    hub = gguf_pack.hub_spec(spec)
    if hub is None:
        raise ValueError(f"{spec!r} is not owner/repo/file.gguf")
    snapshot_download(TOKENIZER_DONOR,
                      allow_patterns=[f"{_DONOR_SUBFOLDER}/{f}" for f in _TOKENIZER_FILES])
    hf_hub_download(hub[0], table_path(hub[1]))
    return hf_hub_download(*hub)


def hub_download_gb(
        spec: str,
        ask_hub: Callable[[str, str], Optional[float]] = gguf_pack._hub_file_gb) -> float:
    """Approximate download for the hub GGUF `spec` names: its first split plus the
    table. A file outside the size list is sized by the hub (`ask_hub`); when the hub
    cannot answer, the default file's size stands in for the message."""
    hub = gguf_pack.hub_spec(spec)
    known = _HUB_GB.get(os.path.basename(hub[1])) if hub is not None else None
    if known is None and hub is not None:
        known = ask_hub(*hub)
    return (known if known is not None else 15.1) + TABLE_GB


def file_size(config: dict) -> int:
    """Bytes of the first split (the weights that load into memory; the table stays on
    disk), from the stamp `materialize()` wrote."""
    return int(config[_CONFIG_FIELD]["size"])


def kv_bytes_per_token(text: dict, bits: int = 0, mtp: bool = False) -> float:
    """What one context token adds to the cache, from a `text_config`: each attention
    layer's keys and values, and the indexer's key, stored twice (raw and pooled) in
    fp16. `bits` is the width of the keys and values: 0 for fp16, else that many bits
    a value plus an fp16 scale and bias per group of 64. `mtp` counts the MTP block,
    one more attention layer with rows of its own."""
    n_attn = sum(1 for t in text["layer_types"] if t == "full_attention") + (1 if mtp else 0)
    values = int(text["num_key_value_heads"]) * int(text["head_dim"]) * 2
    indexer = int(text["indexer_kv_heads"]) * int(text["indexer_head_dim"]) * 2
    attention = values * (bits / 8 + 4 / 64) if bits else values * 2
    return float(n_attn * (attention + indexer * 2))


def is_pack(config: dict) -> bool:
    """True for a model directory `materialize()` built around a Qwen4 GGUF."""
    return _CONFIG_FIELD in config


def is_qwen4_file(path: str) -> bool:
    """True when the GGUF at `path` declares this loader's architecture. Reads only
    the header (gguf-py memory-maps the file)."""
    import gguf
    arch = gguf.GGUFReader(path).fields.get("general.architecture")
    return arch is not None and arch.contents() == _ARCH


@dataclass(frozen=True)
class Geometry:
    """The header facts the layout transforms and the config need. The linear
    attention fields carry `gguf_pack.Geometry`'s names, so its value-head
    permutations apply unchanged."""
    n_layers: int           # decoder layers, NOT counting the MTP block
    hidden: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    k_heads: int            # linear-attention key heads (ssm.group_count)
    v_heads: int            # linear-attention value heads (ssm.time_step_rank)
    k_head_dim: int         # ssm.state_size
    v_head_dim: int
    conv_kernel: int
    layer_types: tuple[str, ...]
    rope_theta: float
    rope_sections: tuple[int, ...]
    rope_dims: int
    rms_eps: float
    context: int
    vocab: int
    eos: int                # tokenizer EOS (<|im_end|>)
    experts: int
    experts_used: int
    expert_ff: int
    shared_ff: int
    hc: int
    hc_rank: int
    idx_heads: int
    idx_head_dim: int
    idx_budget: int
    idx_ratio: int
    ple_layers: tuple[int, ...]     # 0-based
    ngram: int
    heads_per_ngram: int
    ple_conv_kernel: int
    ple_eos: int            # the token that resets an n-gram (<|endoftext|>)
    ple_row_dim: int
    ple_multipliers: tuple[int, ...]
    ple_offsets: tuple[int, ...]
    ple_sizes: tuple[int, ...]
    n_mtp: int = 0          # MTP (next-next-token) blocks after the decoder layers


def _field(reader, key: str):
    f = reader.fields.get(key)
    if f is None:
        raise ValueError(f"GGUF header has no {key!r}")
    return f.contents()


def read_geometry(reader) -> Geometry:
    arch = _field(reader, "general.architecture")
    if arch != _ARCH:
        raise ValueError(f"GGUF architecture {arch!r}; this loader implements {_ARCH!r}")

    def a(key: str):
        return _field(reader, f"{_ARCH}.{key}")

    nextn = reader.fields.get(f"{_ARCH}.nextn_predict_layers")
    n_mtp = int(nextn.contents()) if nextn is not None else 0
    n_layers = int(a("block_count")) - n_mtp
    v_heads, inner = int(a("ssm.time_step_rank")), int(a("ssm.inner_size"))
    recurrent = [bool(r) for r in a("attention.recurrent_layers")][:n_layers]
    ratios = {int(r) for r in a("attention.compress_ratios")} - {0}
    if len(ratios) != 1:
        raise ValueError(f"QSA layers must share one compress ratio, got {sorted(ratios)}")
    embd = next((t for t in reader.tensors if t.name == "token_embd.weight"), None)
    if embd is None:
        raise ValueError("GGUF has no token_embd.weight")
    return Geometry(
        n_layers=n_layers,
        hidden=int(a("embedding_length")),
        n_heads=int(a("attention.head_count")),
        n_kv_heads=int(a("attention.head_count_kv")),
        head_dim=int(a("attention.key_length")),
        k_heads=int(a("ssm.group_count")),
        v_heads=v_heads,
        k_head_dim=int(a("ssm.state_size")),
        v_head_dim=inner // v_heads,
        conv_kernel=int(a("ssm.conv_kernel")),
        layer_types=tuple("linear_attention" if r else "full_attention" for r in recurrent),
        rope_theta=float(a("rope.freq_base")),
        rope_sections=tuple(int(s) for s in a("rope.dimension_sections")),
        rope_dims=int(a("rope.dimension_count")),
        rms_eps=float(a("attention.layer_norm_rms_epsilon")),
        context=int(a("context_length")),
        vocab=int(embd.shape[1]),
        eos=int(_field(reader, "tokenizer.ggml.eos_token_id")),
        experts=int(a("expert_count")),
        experts_used=int(a("expert_used_count")),
        expert_ff=int(a("expert_feed_forward_length")),
        shared_ff=int(a("expert_shared_feed_forward_length")),
        hc=int(a("hyper_connection.count")),
        hc_rank=int(a("hyper_connection.low_rank")),
        idx_heads=int(a("attention.indexer.head_count")),
        idx_head_dim=int(a("attention.indexer.key_length")),
        idx_budget=int(a("attention.indexer.top_k")),
        idx_ratio=ratios.pop(),
        ple_layers=tuple(int(x) for x in a("ple.layers")),
        ngram=int(a("ple.ngram_size")),
        heads_per_ngram=int(a("ple.heads_per_ngram")),
        ple_conv_kernel=int(a("ple.conv_kernel")),
        ple_eos=int(a("ple.eos_token_id")),
        ple_row_dim=int(a("embedding_length_per_layer_input")),
        ple_multipliers=tuple(int(x) for x in a("ple.layer_multipliers")),
        ple_offsets=tuple(int(x) for x in a("ple.head_offsets")),
        ple_sizes=tuple(int(x) for x in a("ple.head_vocab_sizes")),
        n_mtp=n_mtp,
    )


def text_config(g: Geometry) -> dict:
    """The `text_config` mlx-lm's qwen4_exp TextArgs reads, from the header alone."""
    ple_heads = (g.ngram - 1) * g.heads_per_ngram
    return {
        "model_type": "qwen4_moe_text",
        "hidden_size": g.hidden,
        "num_hidden_layers": g.n_layers,
        "num_attention_heads": g.n_heads,
        "num_key_value_heads": g.n_kv_heads,
        "head_dim": g.head_dim,
        "vocab_size": g.vocab,
        "rms_norm_eps": g.rms_eps,
        "max_position_embeddings": g.context,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": g.rope_theta,
            "partial_rotary_factor": g.rope_dims / g.head_dim,
            "mrope_interleaved": True,
            "mrope_section": [s for s in g.rope_sections if s],
        },
        # The n-gram hash resets on the PLE EOS, which mlx-lm reads as the first id.
        "eos_token_id": [g.ple_eos, g.eos],
        "num_experts": g.experts,
        "num_experts_per_tok": g.experts_used,
        "moe_intermediate_size": g.expert_ff,
        "shared_expert_intermediate_size": g.shared_ff,
        "linear_num_key_heads": g.k_heads,
        "linear_num_value_heads": g.v_heads,
        "linear_key_head_dim": g.k_head_dim,
        "linear_value_head_dim": g.v_head_dim,
        "linear_conv_kernel_dim": g.conv_kernel,
        "layer_types": list(g.layer_types),
        "hc_count": g.hc,
        "hc_lowrank": g.hc_rank,
        "indexer_n_heads": g.idx_heads,
        "indexer_kv_heads": 1,
        "indexer_head_dim": g.idx_head_dim,
        "indexer_budget": g.idx_budget,
        "indexer_compress_ratio": g.idx_ratio,
        "ngram_size": g.ngram,
        "heads_per_ngram": g.heads_per_ngram,
        # The first table's size is the first prime above the base; the header's sizes
        # are checked against mlx-lm's rebuilt ones when the table module is built.
        "ngram_vocab_size_base": 10_000_000,
        "ple_embed_dim": ple_heads * g.ple_row_dim,
        "ple_layer_ids": [i + 1 for i in g.ple_layers],     # mlx-lm counts from 1
        "ple_conv_kernel_size": g.ple_conv_kernel,
        "output_gate_type": "sigmoid",
        "hidden_act": "silu",
        "tie_word_embeddings": False,
    }


# ---------------------------------------------------------------- placements

@dataclass(frozen=True)
class Part:
    """One mlx-lm parameter a GGUF tensor (or a row range of it) fills."""
    path: str                   # mlx-lm path, without the `.weight` suffix
    kind: str                   # linear | dense | switch | embedding | vector | conv | a_log | raw
    row_perm: str = ""          # "qkv" | "v" | "v1" | "" (see gguf_pack.row_order)
    col_gather: bool = False    # out_proj: permute the activation, not the weight
    rows: Optional[tuple[str, str]] = None   # (start, stop) row range, by geometry field


# Per layer. Merged tensors list one part per row range, in stored order.
_LAYER: dict[str, tuple[Part, ...]] = {
    "hc_attn_norm.weight": (Part("attn_hyper_connection.hc_norm", "vector"),),
    "hc_attn_down_inject.weight": (Part("attn_hyper_connection.input_mix_weight_down", "linear"),),
    "hc_attn_up.weight": (Part("attn_hyper_connection.input_mix_weight_up", "linear"),),
    "hc_ffn_norm.weight": (Part("mlp_hyper_connection.hc_norm", "vector"),),
    "hc_ffn_down_inject.weight": (Part("mlp_hyper_connection.input_mix_weight_down", "linear"),),
    "hc_ffn_up.weight": (Part("mlp_hyper_connection.input_mix_weight_up", "linear"),),
    # linear attention (gated delta net): [qkv | z] and [beta | alpha] are merged
    "attn_qkv_gate.weight": (
        Part("linear_attn.in_proj_qkv", "linear", row_perm="qkv", rows=("", "conv_dim")),
        Part("linear_attn.in_proj_z", "linear", row_perm="v", rows=("conv_dim", "")),
    ),
    "ssm_beta_alpha.weight": (
        Part("linear_attn.in_proj_b", "dense", row_perm="v1", rows=("", "v_heads")),
        Part("linear_attn.in_proj_a", "dense", row_perm="v1", rows=("v_heads", "")),
    ),
    "ssm_a": (Part("linear_attn.A_log", "a_log", row_perm="v1"),),
    "ssm_dt.bias": (Part("linear_attn.dt_bias", "raw", row_perm="v1"),),
    "ssm_conv1d.weight": (Part("linear_attn.conv1d", "conv", row_perm="qkv"),),
    "ssm_norm.weight": (Part("linear_attn.norm", "vector"),),
    "ssm_out.weight": (Part("linear_attn.out_proj", "linear", col_gather=True),),
    # QSA attention; q_proj holds [q | gate] per head, the order mlx-lm splits
    "attn_q.weight": (Part("self_attn.q_proj", "linear"),),
    "attn_k.weight": (Part("self_attn.k_proj", "linear"),),
    "attn_v.weight": (Part("self_attn.v_proj", "linear"),),
    "attn_output.weight": (Part("self_attn.o_proj", "linear"),),
    "attn_q_norm.weight": (Part("self_attn.q_norm", "vector"),),
    "attn_k_norm.weight": (Part("self_attn.k_norm", "vector"),),
    "indexer.q_norm.weight": (Part("self_attn.indexer.q_layernorm", "vector"),),
    "indexer.k_norm.weight": (Part("self_attn.indexer.k_layernorm", "vector"),),
    # indexer.q_proj and indexer.k_proj: stacked into index_qk_proj by `_convert`
    # MoE
    "ffn_gate_inp.weight": (Part("mlp.gate", "dense"),),
    "ffn_gate_inp_shexp.weight": (Part("mlp.shared_expert_gate", "dense"),),
    "ffn_gate_shexp.weight": (Part("mlp.shared_expert.gate_proj", "linear"),),
    "ffn_up_shexp.weight": (Part("mlp.shared_expert.up_proj", "linear"),),
    "ffn_down_shexp.weight": (Part("mlp.shared_expert.down_proj", "linear"),),
    "ffn_gate_exps.weight": (Part("mlp.switch_mlp.gate_proj", "switch"),),
    "ffn_up_exps.weight": (Part("mlp.switch_mlp.up_proj", "switch"),),
    "ffn_down_exps.weight": (Part("mlp.switch_mlp.down_proj", "switch"),),
    # PLE (one layer)
    "ple_key.weight": (Part("ple.key_proj", "linear"),),
    "ple_value.weight": (Part("ple.value_proj", "linear"),),
    "ple_norm_key.weight": (Part("ple.norm_key", "vector"),),
    "ple_norm_query.weight": (Part("ple.norm_query", "vector"),),
    "ple_norm_conv.weight": (Part("ple.norm_conv", "vector"),),
    "ple_conv1d.weight": (Part("ple.conv1d", "conv"),),
}

_INDEXER = ("indexer.q_proj.weight", "indexer.k_proj.weight")

_GLOBAL: dict[str, tuple[Part, ...]] = {
    "token_embd.weight": (Part("model.embed_tokens", "embedding"),),
    "output.weight": (Part("lm_head", "linear"),),
    "output_hc_norm.weight": (Part("model.hyper_connection_mixer.hc_norm", "vector"),),
    "output_hc_down.weight": (Part("model.hyper_connection_mixer.input_mix_weight_down", "linear"),),
    "output_hc_up.weight": (Part("model.hyper_connection_mixer.input_mix_weight_up", "linear"),),
}


# The MTP block (`blk.<n_layers>`): a QSA layer's tensors, placed under MTP_PATH +
# "block.", and these of its own.
MTP_PATH = "model.mtp."
_NEXTN: dict[str, tuple[Part, ...]] = {
    "nextn.eh_proj.weight": (Part("eh_proj", "linear"),),
    "nextn.enorm.weight": (Part("enorm", "vector"),),
    "nextn.hnorm.weight": (Part("hnorm", "vector"),),
    "nextn.hc_head_norm.weight": (Part("head.hc_norm", "vector"),),
    "nextn.hc_head_down.weight": (Part("head.input_mix_weight_down", "linear"),),
    "nextn.hc_head_up.weight": (Part("head.input_mix_weight_up", "linear"),),
}


def place(name: str, g: Geometry) -> Optional[tuple[Part, ...]]:
    """The parts GGUF tensor `name` fills, () for one `_convert` handles itself (the
    indexer pair, the n-gram table), None for a block past the ones the header
    counts. Raises on a name this loader does not know: a dropped tensor would leave
    a randomly initialized module in the model."""
    if name in _GLOBAL:
        return _GLOBAL[name]
    if name == _PLE_TABLE:
        return ()
    parts = name.split(".", 2)
    if len(parts) == 3 and parts[0] == "blk" and parts[1].isdigit():
        layer = int(parts[1])
        if layer >= g.n_layers + min(g.n_mtp, 1):
            return None
        if parts[2] in _INDEXER:
            return ()
        pre = f"model.layers.{layer}." if layer < g.n_layers else MTP_PATH + "block."
        roles = _LAYER.get(parts[2])
        if roles is None and layer == g.n_layers:
            pre, roles = MTP_PATH, _NEXTN.get(parts[2])
        if roles is not None:
            return tuple(Part(pre + r.path, r.kind, r.row_perm, r.col_gather, r.rows)
                         for r in roles)
    raise ValueError(f"unmapped GGUF tensor {name!r}")


def _row_bound(field: str, g: Geometry, n: int) -> int:
    """Where a merged tensor splits: `""` is its end (`n`)."""
    if field == "":
        return n
    if field == "conv_dim":
        return 2 * g.k_heads * g.k_head_dim + g.v_heads * g.v_head_dim
    if field == "v_heads":
        return g.v_heads
    raise ValueError(f"unknown row bound {field!r}")


def _bf16_rows(t) -> "np.ndarray":
    """A BF16 GGUF tensor as float32 `[rows, cols]`. gguf-py hands BF16 back as raw
    bytes (twice the element count), which read as floats would be garbage."""
    import numpy as np
    u16 = np.frombuffer(np.ascontiguousarray(t.data).tobytes(), dtype=np.uint16)
    f32 = (u16.astype(np.uint32) << 16).view(np.float32)
    return f32.reshape(int(t.shape[1]), int(t.shape[0]))


# ---------------------------------------------------------------- modules

_CLASSES: Optional[tuple[type, type]] = None
# The most expert picks one call multiplies straight from the GGUF blocks: one token's
# top-k (8) with room for a model that routes wider. More picks expand the routed
# experts instead (the block kernel multiplies every input by every picked row, so
# its work grows with the square of the picks).
_BLOCK_PICKS = 16


def _dense_experts() -> bool:
    """CHAD_QWEN4_DENSE_EXPERTS=1 sends every expert call down the expand-and-gather
    path: the switch to pull if the block path is suspected on a new machine."""
    from . import config
    return config.flag("CHAD_QWEN4_DENSE_EXPERTS")


def _module_classes() -> tuple[type, type]:
    """(GGUFSwitchLinear, GGUFNGramTable), built on first use so mlx loads lazily."""
    global _CLASSES
    if _CLASSES is not None:
        return _CLASSES
    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np
    from mlx_lm.models.qwen4_exp.layers import NGramEmbedding

    from . import mlx_gguf

    class GGUFSwitchLinear(nn.Module):
        """The experts of one MoE projection in their GGUF blocks: `weight` is uint8
        `[experts, out, row_bytes]`. Stands in for mlx-lm's `SwitchLinear`.

        Two paths, the same numbers:

        * decode (a handful of picks, `_BLOCK_PICKS`): the picked experts' blocks are
          gathered on the device and multiplied as they are by `mlx_gguf.matmul`, the
          kernel every `GGUFLinear` already runs on. Nothing is expanded and nothing
          is read back, so the step stays one lazy graph.
        * prefill (many picks): the experts the batch routes to are expanded once
          and run through mlx's `gather_mm`. That needs the set of routed experts on
          the host; the three projections of a layer share one routing, so it is
          read back once per layer (`_routed`)."""

        # One layer's routing, shared by its three projections:
        # (indices, used, local, the routing on the host).
        _route: Optional[tuple] = None

        def __init__(self, weight, qtype: int, in_dims: int):
            super().__init__()
            self.weight = weight
            self.qtype, self.in_dims = qtype, in_dims
            self.n_experts, self.out_dims = int(weight.shape[0]), int(weight.shape[1])

        def _blocks(self, x, indices):
            picks = indices.size
            rb = self.weight.shape[2]
            w = self.weight[indices.reshape(-1)].reshape(picks * self.out_dims, rb)
            x = x.squeeze(-2)
            if x.size == self.in_dims:
                # One input for every pick (gate and up of a single token).
                out = mlx_gguf.matmul(x.reshape(1, self.in_dims), w, self.qtype, self.in_dims)
            else:
                # One input per pick (down). The kernel multiplies every input by
                # every row; pick p's own rows are block p of row p.
                x = mx.broadcast_to(x, (*indices.shape, self.in_dims))
                full = mlx_gguf.matmul(x.reshape(picks, self.in_dims), w, self.qtype,
                                       self.in_dims)
                own = mx.arange(picks)
                out = full.reshape(picks, picks, self.out_dims)[own, own]
            return out.reshape(*indices.shape, 1, self.out_dims)

        @classmethod
        def _routed(cls, indices, n_experts: int):
            """(used, local, host): the sorted experts `indices` routes to, `indices`
            renumbered into them, and `indices` as read back. Cached on the indices
            array: mlx-lm's SwitchGLU hands the same one to up, gate and down."""
            route = cls._route
            if route is not None and route[0] is indices:
                return route[1:]
            host = np.asarray(indices)
            used = np.unique(host)
            # `used` is sorted, so the remap keeps a sorted routing sorted.
            remap = np.zeros(n_experts, dtype=np.uint32)
            remap[used] = np.arange(len(used), dtype=np.uint32)
            local = mx.array(remap)[indices]
            GGUFSwitchLinear._route = (indices, used, local, host)
            return used, local, host

        def _gathered(self, x, indices):
            """Each (input, expert) pick through `mlx_gguf.gather_matvec`: the expert's
            blocks read where they lie, one matvec per pick, routing on the device."""
            picks = indices.size
            x = mx.broadcast_to(x.squeeze(-2), (*indices.shape, self.in_dims))
            out = mlx_gguf.gather_matvec(x.reshape(picks, self.in_dims), self.weight,
                                         indices, self.qtype, self.in_dims)
            return out.reshape(*indices.shape, 1, self.out_dims)

        def __call__(self, x, indices, sorted_indices=False):
            if not _dense_experts():
                if indices.size <= mlx_gguf.GATHER_MAX_PICKS and mlx_gguf._on_metal():
                    return self._gathered(x, indices)
                if indices.size <= _BLOCK_PICKS:
                    return self._blocks(x, indices)
            used, local, host = self._routed(indices, self.n_experts)
            rb = self.weight.shape[2]
            w = self.weight[mx.array(used.astype(np.uint32))].reshape(-1, rb)
            dense = mlx_gguf.dequantize(w, self.qtype, self.in_dims, x.dtype)
            dense = dense.reshape(len(used), self.out_dims, self.in_dims)
            if mlx_gguf._on_metal():
                return mx.gather_mm(x, dense.swapaxes(-1, -2), rhs_indices=local,
                                    sorted_indices=sorted_indices)
            # Without Metal: mlx's CPU gather_mm is float32 only and runs one small
            # product per pick on one thread. A sorted routing is one run of rows per
            # expert, so each expert gets a single threaded product instead.
            x32, d32 = x.astype(mx.float32), dense.astype(mx.float32)
            if sorted_indices and host.ndim == 1 and x.shape[0] == host.shape[0]:
                ends = np.searchsorted(host, used, side="right").tolist()
                starts = [0] + ends[:-1]
                out = mx.concatenate([x32[a:b] @ d32[j].T
                                      for j, (a, b) in enumerate(zip(starts, ends))], axis=0)
            else:
                out = mx.gather_mm(x32, d32.swapaxes(-1, -2), rhs_indices=local,
                                   sorted_indices=sorted_indices)
            return out.astype(x.dtype)

    class GGUFNGramTable(NGramEmbedding):
        """mlx-lm's n-gram embedding over the GGUF table, memory-mapped.

        The hash is mlx-lm's (its `_ngram_tokens` and constants, checked against the
        header's). Where mlx-lm keeps one `nn.Embedding` per head, this gathers the
        hashed rows' raw blocks from the memory map on the host and decodes only
        those: 16 rows of 128 values per token, from a table that never enters
        wired memory."""

        def __init__(self, args, *, ple_layer_index: int, table: "np.ndarray",
                     qtype: int, g: Geometry, dtype,
                     source: Optional[tuple[str, int]] = None):
            # Not NGramEmbedding.__init__: it would build 16 tables of ~10M rows.
            nn.Module.__init__(self)
            self.ngram_size = args.ngram_size
            self.heads_per_ngram = args.heads_per_ngram
            self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
            self.eos_token_id = g.ple_eos
            self.head_vocab_sizes = list(g.ple_sizes)
            self._mults = mx.array(list(g.ple_multipliers), dtype=mx.int64)
            self._sizes = mx.array(list(g.ple_sizes), dtype=mx.int64)
            self._offsets = mx.array(list(g.ple_offsets), dtype=mx.int64)
            self._table, self._qtype, self._row_dim = table, qtype, g.ple_row_dim
            self._dtype = dtype
            # (file, byte offset of row 0): the rows are read with one pread each, side
            # by side, instead of indexing the memory map. A row not in the page cache
            # is a fault from disk, and numpy's gather takes its 16 faults one after
            # another (1.9 ms a token on an M1, against 0.37 ms for the parallel reads),
            # on the critical path between two decode steps.
            self._rows = _RowReader(*source, int(table.shape[1])) if source else None

        def _host_rows(self, ids, cache):
            """The hashed rows computed on the host, and the cache's n-gram context
            updated, when no row is padded: the same integer arithmetic as the
            graph below (each product fits in int64 and the xor of two non-negative
            values stays non-negative, so `%` agrees), without sending a dozen tiny
            ops to the GPU and waiting for them between two decode steps. None when
            the batch carries padding (`cache.lengths`)."""
            if cache is not None and cache.lengths is not None:
                return None
            n, eos = self.ngram_size, self.eos_token_id
            ids_h = np.asarray(ids)
            if cache is not None and cache[3] is not None:
                prev = np.asarray(cache[3]) ^ ids_h.dtype.type(eos)
            else:
                prev = np.full((ids_h.shape[0], n - 1), eos, dtype=ids_h.dtype)
            history = np.concatenate([prev, ids_h], axis=1)
            if cache is not None:
                cache[3] = mx.array(np.ascontiguousarray(history[:, -(n - 1):])
                                    ^ ids_h.dtype.type(eos))
            hist = history.astype(np.int64)
            new = hist.shape[1] - (n - 1)
            tokens = [hist[:, n - 1:], hist[:, n - 2:n - 2 + new]]
            for s in range(2, n):
                older = hist[:, n - 1 - s:n - 1 - s + new]
                tokens.append(np.where(tokens[-1] == eos, eos, older))
            mults, sizes, offsets = self._host_consts
            mixed = tokens[0] * mults[0]
            rows = []
            for s in range(1, n):
                mixed = mixed ^ (tokens[s] * mults[s])
                lo = (s - 1) * self.heads_per_ngram
                hi = lo + self.heads_per_ngram
                rows.append(mixed[..., None] % sizes[lo:hi] + offsets[lo:hi])
            return np.concatenate(rows, axis=-1)

        @property
        def _host_consts(self):
            return (np.asarray(self._mults), np.asarray(self._sizes),
                    np.asarray(self._offsets))

        def __call__(self, ids, cache=None):
            rows = self._host_rows(ids, cache)
            if rows is None:
                rows = self._graph_rows(ids, cache)
            flat = rows.reshape(-1)
            raw = mx.array(self._rows.gather(flat) if self._rows is not None
                           else np.ascontiguousarray(self._table[flat]))
            emb = mlx_gguf.dequantize(raw, self._qtype, self._row_dim, self._dtype)
            return emb.reshape(*rows.shape[:-1], self.ngram_heads * self._row_dim)

        def _graph_rows(self, ids, cache):
            """mlx-lm's hash as an op graph, read back: the path for padded rows."""
            n, eos = self.ngram_size, self.eos_token_id
            if cache is not None and cache[3] is not None:
                prev = cache[3] ^ eos
            else:
                prev = mx.full((ids.shape[0], n - 1), eos, ids.dtype)
            history = mx.concatenate([prev, ids], axis=1)
            if cache is not None:
                from mlx_lm.models.qwen4_exp.layers import _keep_last
                cache[3] = _keep_last(history, n=n - 1, lengths=cache.lengths) ^ eos
            tokens = self._ngram_tokens(history.astype(mx.int64))
            mixed = tokens[0] * self._mults[0]
            rows = []
            for s in range(1, n):
                mixed = mx.bitwise_xor(mixed, tokens[s] * self._mults[s])
                lo = (s - 1) * self.heads_per_ngram
                hi = lo + self.heads_per_ngram
                rows.append(mixed[..., None] % self._sizes[lo:hi] + self._offsets[lo:hi])
            return np.asarray(mx.concatenate(rows, axis=-1))       # [B, S, heads]

    _CLASSES = (GGUFSwitchLinear, GGUFNGramTable)
    return _CLASSES


class _RowReader:
    """Rows of a fixed-width table in a file, read with parallel preads (the GIL is
    released while each one waits on the disk)."""

    _pool: "Optional[ThreadPoolExecutor]" = None

    def __init__(self, path: str, offset: int, row_bytes: int):
        self.fd = os.open(path, os.O_RDONLY)
        self.offset, self.row_bytes = offset, row_bytes

    def gather(self, rows) -> "np.ndarray":
        import numpy as np
        if _RowReader._pool is None:
            from concurrent.futures import ThreadPoolExecutor
            _RowReader._pool = ThreadPoolExecutor(16, thread_name_prefix="chad-ngram")
        rb, base, fd = self.row_bytes, self.offset, self.fd
        parts = list(_RowReader._pool.map(lambda r: os.pread(fd, rb, base + int(r) * rb),
                                          rows.tolist()))
        if any(len(p) != rb for p in parts):
            raise OSError("short read from the n-gram table")
        return np.frombuffer(b"".join(parts), dtype=np.uint8).reshape(len(parts), rb)


# ---------------------------------------------------------------- decode fast path

class Rewind:
    """What one forward leaves behind so its recurrent caches can be put back to any
    prefix of the tokens it read, without reading them again.

    A speculative verify reads the pending token and the drafts in one forward. When
    a draft is rejected the caches must describe only the tokens before it. The
    attention caches trim; the recurrent ones cannot, and a second forward over the
    accepted tokens costs about as much as the verify did. But every recurrent state
    here is a function of values the forward already computed, row by row:

    * a deltanet layer's conv window is a slice of the conv input, and its state is
      the recurrence run over the first rows of q, k, v, a and b (one small kernel);
    * the PLE layer's conv window and n-gram context are slices of what it read;
    * the MTP block's held residual is one row of the last layer's output.

    The engine runs a verify inside `rewinding()`; the compiled layers,
    the PLE path and the drafting forward record into it, and `land(n)` rewrites the
    caches to the state after the forward's first `n` tokens. `covers` says whether
    every recurrent cache was recorded (a layer that took the stock graph records
    nothing, and the engine then reads the accepted tokens again instead)."""

    def __init__(self) -> None:
        self._steps: list = []
        self._parts: dict[int, set] = {}

    def record(self, cache, part: str, step: Callable[[int], None]) -> None:
        self._parts.setdefault(id(cache), set()).add(part)
        self._steps.append(step)

    def covers(self, caches: list) -> bool:
        """True when each of `caches` (the recurrent ones) has all its parts: a
        deltanet layer's two arrays, two more on the PLE layer, or the held residual."""
        want = {1: {"held"}, 2: {"gdn"}, 4: {"gdn", "ple"}}
        return all(self._parts.get(id(c)) == want.get(len(c.cache)) for c in caches)

    def land(self, n: int) -> None:
        for step in self._steps:
            step(n)


# The collector a verify forward records into, or None (every other forward).
REWIND: Optional[Rewind] = None


@contextlib.contextmanager
def rewinding(on: bool = True) -> Iterator[Optional[Rewind]]:
    """Record the forwards run inside into a fresh `Rewind` (None when not `on`)."""
    global REWIND
    rewind = Rewind() if on else None
    REWIND = rewind
    try:
        yield rewind
    finally:
        REWIND = None


def _gdn_step(gdn: "nn.Module", x: "mx.array", conv_state: "mx.array", state: "mx.array"):
    """mlx-lm's `GatedDeltaNet.__call__` for an unpadded step with a warm cache, op
    for op, also returning what `Rewind` needs: the conv input and the recurrence's
    inputs. (out, conv window, state, conv input, q, k, v, a, b)."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.layers.recurrent import gated_delta_update, normalize_qk
    B, S, _ = x.shape
    mixed_qkv = gdn.in_proj_qkv(x)
    z = gdn.in_proj_z(x).reshape(B, S, gdn.n_v, gdn.dv)
    b = gdn.in_proj_b(x)
    a = gdn.in_proj_a(x)
    conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
    window = mx.contiguous(conv_input[:, -(gdn.conv_kernel_size - 1):])
    conv_out = nn.silu(gdn.conv1d(conv_input))
    q, k, v = mx.split(conv_out, [gdn.key_dim, 2 * gdn.key_dim], axis=-1)
    q = q.reshape(B, S, gdn.n_k, gdn.dk)
    k = k.reshape(B, S, gdn.n_k, gdn.dk)
    v = v.reshape(B, S, gdn.n_v, gdn.dv)
    q, k = normalize_qk(q, k, inv_scale=gdn.dk**-0.5, eps=1e-6)
    out, state = gated_delta_update(q, k, v, a=a, b=b, A_log=gdn.A_log,
                                    dt_bias=gdn.dt_bias, state=state, mask=None,
                                    use_kernel=not gdn.training)
    out = gdn.out_proj(gdn.norm(out, gate=z).reshape(B, S, -1))
    return out, window, state, conv_input, q, k, v, a, b


def _record_gdn(rw: Rewind, cache, gdn: "nn.Module", state0: "mx.array", parts) -> None:
    import mlx.core as mx
    from mlx_lm.layers.recurrent import gated_delta_update
    conv_input, q, k, v, a, b = parts
    keep = gdn.conv_kernel_size - 1

    def land(n: int) -> None:
        cache[0] = mx.contiguous(conv_input[:, n:n + keep])
        _, cache[1] = gated_delta_update(
            q[:, :n], k[:, :n], v[:, :n], a=a[:, :n], b=b[:, :n], A_log=gdn.A_log,
            dt_bias=gdn.dt_bias, state=state0, mask=None, use_kernel=not gdn.training)
    rw.record(cache, "gdn", land)


def _record_ple(rw: Rewind, cache, ple: "nn.Module", ids: "mx.array", before) -> None:
    """The PLE layer's two windows after a step that read `ids`: `before` is the
    pair (conv window, n-gram context) as the step found them. Both are the last
    rows of (old window, new rows); the conv window is longer than any verify, so
    the new rows are all still in it."""
    import mlx.core as mx
    conv0, ngram0 = before
    conv1, S = cache[2], ids.shape[1]
    length = conv1.shape[1]
    if S > length:
        return                      # rows already pushed out: not recoverable
    eos = ple.ple_embedding.eos_token_id
    seen = mx.concatenate([ngram0, (ids ^ eos).astype(ngram0.dtype)], axis=1)
    width = ngram0.shape[1]

    def land(n: int) -> None:
        cache[2] = mx.contiguous(mx.concatenate(
            [conv0[:, n:], conv1[:, length - S:length - S + n]], axis=1))
        cache[3] = mx.contiguous(seen[:, n:n + width])
    rw.record(cache, "ple", land)


def install_fastpath(model: "nn.Module") -> bool:
    """Compile each layer's decode step, in place.

    Decode builds the whole forward in Python every token, after waiting for the
    previous token (the n-gram table needs its value on the host), so graph-building
    time is spent with the GPU idle; and the hyper-connections, gates and norms are
    dozens of small kernels a layer. A compiled body is one call that replays a
    traced graph with its elementwise chains fused. Per layer:

    * deltanet layers: the attention-side hyper-connection, the deltanet and the
      inject, with the conv and recurrent state passed in and returned;
    * attention layers: the hyper-connection and the inject (the attention itself
      keeps its own path: its cache grows by an offset each step);
    * every layer: the MoE side (hyper-connection, router, experts, shared expert,
      inject).

    Steps of up to FAST_MAX_TOKENS take it (decode, and a speculative verify); a
    prefill chunk keeps the stock graph.
    The PLE layer adds its n-gram embedding on the stock path first (the read
    happens on the host), then takes the compiled bodies like any deltanet layer.
    Greedy tokens were checked identical to the stock graph. CHAD_NO_FASTPATH=1
    skips it."""
    from . import config
    if config.flag("CHAD_NO_FASTPATH"):
        return False
    import mlx.core as mx
    from mlx_lm.models.qwen4_exp.layers import _inject

    mtp = model.model.mtp if has_mtp(model) else None
    # The MTP block is one more attention layer: the same bodies serve its drafts
    # and the rows a main forward writes into its cache.
    for layer in [*model.model.layers, *([mtp.block] if mtp is not None else [])]:
        base = type(layer)
        if base in _FAST_CLASSES.values():
            continue
        hc_mlp, mlp = layer.mlp_hyper_connection, layer.mlp
        _fuse_gate_up(mlp.shared_expert)

        def mlp_body(h, hc_mlp=hc_mlp, mlp=mlp):
            x, inject = hc_mlp(h)
            return _inject(h, mlp(x), inject)
        layer._mlp_fast = mx.compile(mlp_body)
        if layer.layer_type == "linear_attention":
            def gdn_body(h, conv, state, layer=layer):
                x, inject = layer.attn_hyper_connection(h)
                x, *rest = _gdn_step(layer.linear_attn, x, conv, state)
                return (_inject(h, x, inject), *rest)
            layer._gdn_fast = mx.compile(gdn_body)
        else:
            def pre_body(h, layer=layer):
                return layer.attn_hyper_connection(h)
            layer._pre_fast = mx.compile(pre_body)
            layer._inject_fast = mx.compile(_inject)
        layer.__class__ = _fast_layer_class(base)
    if mtp is not None:
        _compile_draft(mtp, model.model.embed_tokens)
    return True


def _compile_draft(mtp: "nn.Module", embed: "nn.Module") -> None:
    """Give the MTP block `draft_step`: one drafted token as two compiled calls
    around the attention.

    A draft is the block, its head and the output matrix, once per drafted token,
    and the stock graph builds each from a few hundred small ops in Python while
    the GPU waits. Here the token's embedding, the two norms, `eh_proj` and the
    attention-side hyper-connection are one traced call; the inject, the MoE side
    and the head are another. The attention between them keeps its own path, as in
    the decoder layers (its cache grows by an offset each step)."""
    import mlx.core as mx
    from mlx_lm.models.qwen4_exp.layers import _inject
    block = mtp.block

    def front(token, residual):
        e = mtp.enorm(embed(token))
        B, S, _ = e.shape
        e = mx.broadcast_to(e[:, :, None], (B, S, mtp.hc, mtp.d))
        h = mtp.hnorm(residual).reshape(B, S, mtp.hc, mtp.d)
        h = mtp.eh_proj(mx.concatenate([e, h], axis=-1)).reshape(B, S, -1)
        x, inject = block.attn_hyper_connection(h)
        return h, x, inject

    def back(h, attended, inject):
        h = _inject(h, attended, inject)
        x, inject = block.mlp_hyper_connection(h)
        residual = _inject(h, block.mlp(x), inject)
        return residual, mtp.head(residual)

    mtp._draft_front = mx.compile(front)
    mtp._draft_back = mx.compile(back)


def _fuse_gate_up(mlp: "nn.Module") -> None:
    """Give the shared expert one gate|up projection for decode widths: two
    512-row matvecs on the same input become one of 1024 rows (one launch, twice
    the rows in flight). Each row's result is the same either way. `gate_proj` and
    `up_proj` become views of the fused weight, so no memory is added; wider
    inputs keep the two projections."""
    gate, up = mlp.gate_proj, mlp.up_proj
    if not (gguf_pack.is_gguf_linear(gate) and gguf_pack.is_gguf_linear(up)):
        return
    try:
        fused = gguf_pack.fuse_rows([gate, up])
    except ValueError:              # the two roles are stored in different formats
        return
    n = gate.out_dims
    mlp.gate_proj = gguf_pack.row_slice(fused, 0, n)
    mlp.up_proj = gguf_pack.row_slice(fused, n, 2 * n)
    mlp.gate_up = fused
    mlp.__class__ = _fused_mlp_class(type(mlp))


_FUSED_MLP: dict = {}


def _fused_mlp_class(base: type) -> type:
    cls = _FUSED_MLP.get(base)
    if cls is None:
        import mlx.core as mx
        import mlx.nn as nn

        def __call__(self, x):
            if x.shape[-2] > FAST_MAX_TOKENS:
                return base.__call__(self, x)
            gate, up = mx.split(self.gate_up(x), [self.gate_proj.out_dims], axis=-1)
            return self.down_proj(nn.silu(gate) * up)
        cls = type(base.__name__, (base,), {"__call__": __call__})
        _FUSED_MLP[base] = cls
    return cls


_FAST_CLASSES: dict = {}
# The widest step the compiled bodies take: a decode step, and a speculative verify
# (the draft plus one). Each width traces once; a prefill chunk is wider and keeps
# the stock graph.
FAST_MAX_TOKENS = 16


def _fast_layer_class(base: type) -> type:
    cls = _FAST_CLASSES.get(base)
    if cls is not None:
        return cls

    def __call__(self, h, *, mask, conv_mask, cache, ids):
        # A deltanet cache carries `lengths` once a batch is left-padded; an
        # attention layer's pair has no such field.
        if (h.shape[1] > FAST_MAX_TOKENS or conv_mask is not None or cache is None
                or (self.layer_type == "linear_attention"
                    and (cache.lengths is not None
                         or cache[0] is None or cache[1] is None))):
            return base.__call__(self, h, mask=mask, conv_mask=conv_mask, cache=cache,
                                 ids=ids)
        rw = REWIND
        if self.ple is not None:
            # The n-gram read happens on the host; the stock PLE adds it.
            before = (cache[2], cache[3])
            h = h + self.ple(h, ids, cache, mask=None)
            if rw is not None and before[0] is not None and before[1] is not None:
                _record_ple(rw, cache, self.ple, ids, before)
        if self.layer_type == "linear_attention":
            state0 = cache[1]
            h, cache[0], cache[1], *parts = self._gdn_fast(h, cache[0], cache[1])
            cache.advance(h.shape[1])
            if rw is not None:
                _record_gdn(rw, cache, self.linear_attn, state0, parts)
        else:
            x, inject = self._pre_fast(h)
            h = self._inject_fast(h, self.self_attn(x, mask, cache), inject)
        return self._mlp_fast(h)

    cls = type(f"Fast{base.__name__}", (base,), {"__call__": __call__})
    _FAST_CLASSES[base] = cls
    return cls


# ---------------------------------------------------------------- load

# Queries a step may carry and still gather its picked rows from the quantized cache
# (decode, a drafted span's verify); a longer chunk dequantizes the layer once instead.
_Q8_GATHER_QUERIES = 16


def _attention_class() -> type:
    """mlx-lm's Qwen4 attention, able to read an 8-bit attention cache.

    mlx-lm sends a quantized cache down its dense masked path: every step scores
    every cached row, which is what sparse attention exists to avoid. Here a step
    gathers only the rows the indexer picked, still packed, and dequantizes those
    (at most budget + ratio rows per query); a prefill chunk dequantizes the layer's
    cache once, as a transient, and runs mlx-lm's own sparse path on it. Every query
    reads the dequantized rows, its own chunk's included, so what a token sees does
    not depend on how the prompt was chunked and a rewind + re-feed repeats it.

    With an fp16 cache this is mlx-lm's `Attention.__call__` untouched."""
    import mlx.core as mx
    from mlx_lm.models.qwen4_exp import layers as q4

    class QuantizedCacheAttention(q4.Attention):
        def __call__(self, x, mask=None, cache=None):
            kv = cache[0] if cache is not None else None
            if kv is None or not _is_quantized_cache(kv):
                return super().__call__(x, mask=mask, cache=cache)
            idx_cache = cache[1]
            B, S, _ = x.shape
            offset = kv.offset
            q, gate = mx.split(self.q_proj(x).reshape(B, S, self.n_heads, -1), 2, axis=-1)
            gate = gate.reshape(B, S, -1)
            q = self.q_norm(q).transpose(0, 2, 1, 3)
            k = self.k_norm(self.k_proj(x).reshape(B, S, self.n_kv_heads, -1)).transpose(
                0, 2, 1, 3)
            v = self.v_proj(x).reshape(B, S, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
            q, k = self.rope(q, offset=offset), self.rope(k, offset=offset)
            kq, vq = kv.update_and_fetch(k, v)
            selection = self.indexer(x, idx_cache)

            def floats(packed):
                return mx.dequantize(*packed, group_size=kv.group_size, bits=kv.bits)

            if selection is None:
                # Nothing reads the indexer cache: keep its graph from growing.
                kv.keys = (mx.depends(kv.keys[0], (idx_cache.keys, idx_cache.values)),
                           *kv.keys[1:])
                out = mx.fast.scaled_dot_product_attention(
                    q, floats(kq), floats(vq), scale=self.scale, mask=mask)
            elif S <= _Q8_GATHER_QUERIES:
                out = self._gathered(q, kv, *selection)
            else:
                tok, valid = selection
                keys, values = floats(kq), floats(vq)
                kv_len = keys.shape[2]
                if (self.sparse_attention and B == 1
                        and kv_len >= self._min_context(q, keys, values)):
                    out = self._sparse_attention(q, keys, values, tok, valid)
                else:
                    out = mx.fast.scaled_dot_product_attention(
                        q, keys, values, scale=self.scale,
                        mask=q4._key_mask(tok, valid, kv_len))
            out = out.transpose(0, 2, 1, 3).reshape(B, S, -1)
            return self.o_proj(out * mx.sigmoid(gate))

        def _gathered(self, q, kv, tok, valid):
            """Attention of each query over its picked rows, gathered packed from the
            cache buffers and dequantized: `tok`/`valid` are `[B, S, picks]`."""
            B, H, S, D = q.shape
            G = H // self.n_kv_heads
            T = kv.keys[0].shape[2]
            # (b, g, t) is row (b * kv_heads + g) * T + t of a flat [B*kv_heads*T, …].
            first = mx.arange(0, B * self.n_kv_heads * T, T).reshape(B, -1, 1, 1)
            rows = first + tok[:, None]                       # [B, kv_heads, S, picks]

            def picked(packed):
                parts = [mx.take(a.reshape(-1, a.shape[-1]), rows, axis=0) for a in packed]
                return mx.dequantize(*parts, group_size=kv.group_size, bits=kv.bits)

            # One SDPA batch entry per (kv head, query), its G query heads as rows.
            lead = B * self.n_kv_heads * S
            k = picked(kv.keys).reshape(lead, 1, -1, D)
            v = picked(kv.values).reshape(lead, 1, k.shape[2], -1)
            qg = q.reshape(B, self.n_kv_heads, G, S, D).transpose(0, 1, 3, 2, 4)
            qg = qg.reshape(lead, G, 1, D)
            m = mx.broadcast_to(valid[:, None], (B, self.n_kv_heads, *valid.shape[1:]))
            out = mx.fast.scaled_dot_product_attention(
                qg, k, v, scale=self.scale, mask=m.reshape(lead, 1, 1, -1))
            out = out.reshape(B, self.n_kv_heads, S, G, -1).transpose(0, 1, 3, 2, 4)
            return out.reshape(B, H, S, -1)

    return QuantizedCacheAttention


def install_attention(model: "nn.Module") -> None:
    """Put `_attention_class()` in place of each attention layer's `self_attn`,
    sharing its parameters and settings."""
    cls = _attention_class()
    layers = list(model.model.layers)
    if "mtp" in model.model:
        layers.append(model.model.mtp.block)
    for layer in layers:
        if layer.layer_type != "full_attention" or isinstance(layer.self_attn, cls):
            continue
        old = layer.self_attn
        new = dict.__new__(cls)
        new.__dict__.update(old.__dict__)
        # A Module keeps its arrays and submodules as dict items; `Module.update` is
        # the parameter-tree update, not this.
        dict.update(new, old)
        layer.self_attn = new


def _mtp_classes() -> tuple[type, type]:
    """(MTP, DraftingModel): Qwen4's multi-token-prediction block, and mlx-lm's
    Qwen4ExpModel that keeps the block's own cache in step.

    The block is one more QSA layer, with a cache of its own over the whole context.
    At position t it reads token t and the main model's hyper-connection residual
    from position t-1 (the residual that predicted token t), and through its own head
    and the shared output matrix predicts token t+1: one token further than the main
    model has read. Fed its own residual and its own prediction it goes on to t+2 and
    beyond, each step less sure. The graph is llama.cpp's `graph_mtp` (MIT).

    `DraftingModel` takes a cache list with two more entries than layers: the block's
    cache pair and a one-array cache holding the last position's residual. Every
    forward then also writes the block's rows for the tokens it read, so prefill,
    decode, a re-feed after a rollback and a checkpoint all leave the block's cache
    describing the same tokens as the main one, and the engine's rollback treats the
    held residual like any other recurrent state. Writing rows runs only the block's
    key and value projections: nothing reads its output there."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.layers.attention import create_attention_mask
    from mlx_lm.layers.recurrent import create_ssm_mask
    from mlx_lm.models.qwen4_exp import layers as q4
    from mlx_lm.models.qwen4_exp.model import Qwen4ExpModel

    class MTP(nn.Module):
        def __init__(self, args):
            super().__init__()
            self.d, self.hc = args.hidden_size, args.hc_count
            self.block = q4.DecoderLayer(args, layer_idx=args.layer_types.index("full_attention"))
            self.block.ple = None
            self.eh_proj = nn.Linear(2 * self.d, self.d, bias=False)
            self.enorm = q4.RMSNorm(self.d, eps=args.rms_norm_eps)
            self.hnorm = q4.RMSNorm(self.d * self.hc, group_size=self.d, eps=args.rms_norm_eps)
            self.head = q4.GatedResidual(args, use_combine=False)

        def __call__(self, embeddings, residual, cache):
            """The block's residual `[B, S, hc * d]` for tokens with `embeddings`
            `[B, S, d]`, each paired with the `residual` of the position before it;
            appends their rows to `cache` (the block's pair)."""
            B, S, _ = embeddings.shape
            e = mx.broadcast_to(self.enorm(embeddings)[:, :, None], (B, S, self.hc, self.d))
            h = self.hnorm(residual).reshape(B, S, self.hc, self.d)
            x = self.eh_proj(mx.concatenate([e, h], axis=-1)).reshape(B, S, -1)
            mask = create_attention_mask(x, cache=cache[0])
            return self.block(x, mask=mask, conv_mask=None, cache=cache, ids=None)

        def draft_step(self, embed, token, residual, cache):
            """One drafted position: `token` `[1, 1]` paired with `residual`, the
            block's (or the main model's) residual of the position before it.
            Returns the block's residual, to feed the next step, and the hidden
            state the output matrix reads. Appends the position's rows to `cache`,
            like `__call__`."""
            if "_draft_front" not in self.__dict__:
                residual = self(embed(token), residual, cache)
                return residual, self.head(residual)
            h, x, inject = self._draft_front(token, residual)
            attended = self.block.self_attn(x, None, cache)
            return self._draft_back(h, attended, inject)

    class DraftingModel(Qwen4ExpModel):
        def __call__(self, ids, cache=None, input_embeddings=None):
            n = len(self.layers)
            if cache is None or len(cache) == n:
                return super().__call__(ids, cache, input_embeddings)
            e = self.embed_tokens(ids) if input_embeddings is None else input_embeddings
            mask = create_attention_mask(e, cache=cache[self.first_attention][0])
            conv_mask = create_ssm_mask(e, cache=cache[self.first_linear])
            h = mx.tile(e, (1, 1, self.hc))
            for layer, c in zip(self.layers, cache[:n], strict=True):
                h = layer(h, mask=mask, conv_mask=conv_mask, cache=c, ids=ids)
            rows, held = cache[n], cache[n + 1]
            before = held[0] if held[0] is not None \
                else mx.zeros((h.shape[0], 1, h.shape[-1]), dtype=h.dtype)
            self.mtp(e, mx.concatenate([before, h[:, :-1]], axis=1), rows)
            # A copy: a slice would keep the whole chunk's residual alive.
            held[0] = mx.contiguous(h[:, -1:])
            rw = REWIND
            if rw is not None:
                def land(n: int, h=h, held=held) -> None:
                    held[0] = mx.contiguous(h[:, n - 1:n])
                rw.record(held, "held", land)
            # Nothing in this forward reads the block's rows: tie them to the output
            # so they are computed with it and their graph does not grow.
            return mx.depends(self.hyper_connection_mixer(h), mtp_cache_arrays(rows, held))

    return MTP, DraftingModel


def mtp_cache_arrays(rows, held) -> list:
    """Every array of the MTP block's cache pair `rows` and of `held`."""
    out = [held[0]] if held[0] is not None else []
    for member in rows.caches:
        for part in (member.keys, member.values):
            if part is not None:
                # A quantized member holds (packed, scales, biases): a tuple, or a
                # list once a checkpoint has been loaded into it.
                out.extend(part if isinstance(part, (tuple, list)) else [part])
    return out


def install_mtp(model: "nn.Module") -> None:
    """Give `model` (mlx-lm's qwen4_exp Model) an MTP block at `model.model.mtp`,
    with mlx-lm's default weights, and the forward that keeps its cache."""
    MTP, DraftingModel = _mtp_classes()
    old = model.model
    new = dict.__new__(DraftingModel)
    new.__dict__.update(old.__dict__)
    dict.update(new, old)
    new.mtp = MTP(model.args.text)
    model.model = new
    install_attention(model)


# The rows of the output matrix a draft scores, most useful first: the tokens chad's
# agent emits, then common source and prose tokens (tools/draft_vocab.py builds it).
_DRAFT_VOCAB = "qwen4_draft_vocab.bin"
DRAFT_HEAD_ROWS = 65536
# Tokens of the session that the list lacks (the prompt's, and those the model
# emitted): the oldest goes first past this many.
_DRAFT_HEAD_EXTRA = 16384


class DraftHead:
    """A slice of the output matrix for drafting.

    A draft only needs a likely next token, and the verify decides what is kept, so
    a draft may pick from fewer rows than the model's 248k: reading every row of
    the 350 MB matrix is most of a draft's time. This holds two slices, each
    gathered into a matrix of its own, and the map from a row back to its token id:

    * `rows` rows of the ranked list in `_DRAFT_VOCAB`, fixed for the session;
    * the session's own tokens that the list lacks. A token outside both slices can
      never be drafted, so the round that needed it stops there: the engine reports
      the prompt's tokens and each token the verify chose (`note`), and the second
      slice is rebuilt before the next draft (`refresh`; it is small).

    Only which drafts are right depends on any of this, never the output."""

    def __init__(self, full: "nn.Module", ranked: "np.ndarray", rows: int,
                 extra: int = _DRAFT_HEAD_EXTRA):
        import mlx.core as mx
        import numpy as np
        self.full = full
        self.vocab = int(full.weight.shape[0])
        base = ranked[:rows].astype(np.uint32)
        self._have = set(base.tolist())
        self._extra: dict[int, None] = {}
        self._extra_cap = extra
        self._stale = False
        self._base_ids = mx.array(base)
        self._base = self._slice(self._base_ids)
        self.ids = self._base_ids
        self._more: Optional["nn.Module"] = None

    def _slice(self, ids: "mx.array") -> "nn.Module":
        import mlx.core as mx
        w = mx.contiguous(mx.take(self.full.weight, ids, axis=0))
        mx.eval(w, ids)
        GGUFLinear, _ = gguf_pack._module_classes()
        return GGUFLinear(w, self.full.qtype, self.full.in_dims)

    def __len__(self) -> int:
        return int(self.ids.shape[0])

    def note(self, tokens: "Iterable[int]") -> None:
        """`tokens` are in the session's context: have their rows from the next
        `refresh` on."""
        for token in tokens:
            if token in self._have or not 0 <= token < self.vocab:
                continue
            self._have.add(token)
            self._extra[token] = None
            self._stale = True
        while len(self._extra) > self._extra_cap:
            oldest = next(iter(self._extra))
            del self._extra[oldest]
            self._have.discard(oldest)

    def refresh(self) -> None:
        """Rebuild the session's slice if `note` changed it."""
        if not self._stale:
            return
        import mlx.core as mx
        import numpy as np
        self._stale = False
        if not self._extra:
            self.ids, self._more = self._base_ids, None
            return
        more = mx.array(np.fromiter(self._extra, np.uint32, len(self._extra)))
        self._more = self._slice(more)
        self.ids = mx.concatenate([self._base_ids, more])
        mx.eval(self.ids)

    def _scores(self, h: "mx.array") -> "mx.array":
        import mlx.core as mx
        base = self._base(h).reshape(-1)
        if self._more is None:
            return base
        return mx.concatenate([base, self._more(h).reshape(-1)])

    def argmax(self, h: "mx.array") -> "mx.array":
        """The token id (a scalar array) the slices score highest for hidden `h`."""
        import mlx.core as mx
        return mx.take(self.ids, mx.argmax(self._scores(h)))

    def logits(self, h: "mx.array") -> "mx.array":
        """Logits over the whole vocabulary, `[vocab]`: the slices', and -inf for
        every token outside them (a draft never proposes those)."""
        import mlx.core as mx
        sub = self._scores(h)
        out = mx.full((self.vocab,), -mx.inf, dtype=sub.dtype)
        return mx.put_along_axis(out, self.ids.astype(mx.int32), sub, axis=0)


def draft_head(model: "nn.Module", rows: int = DRAFT_HEAD_ROWS) -> Optional[DraftHead]:
    """The draft head for `model`, or None to draft over the whole output matrix:
    `rows` of 0, no MTP block, an output matrix that is not in GGUF blocks, or a
    ranked list that does not fit this vocabulary."""
    head = model.lm_head
    if rows <= 0 or not has_mtp(model) or not gguf_pack.is_gguf_linear(head) \
            or "gather" in head:
        return None
    import numpy as np
    path = os.path.join(os.path.dirname(__file__), _DRAFT_VOCAB)
    try:
        ranked = np.fromfile(path, dtype="<u4")
    except OSError:
        return None
    vocab = int(head.weight.shape[0])
    if ranked.size == 0 or int(ranked.max()) >= vocab or min(rows, ranked.size) * 2 > vocab:
        return None
    return DraftHead(head, ranked, rows)


def make_mtp_cache() -> list:
    """The two cache entries a drafting model takes after its layers': the MTP
    block's pair, and the held residual."""
    from mlx_lm.models.cache import ArraysCache, CacheList, KVCache
    return [CacheList(KVCache(), KVCache()), ArraysCache(1)]


def has_mtp(model: "nn.Module") -> bool:
    return "mtp" in model.model


def _is_quantized_cache(cache) -> bool:
    from mlx_lm.models.cache import QuantizedKVCache
    return isinstance(cache, QuantizedKVCache)


def table_path(gguf_path: str) -> str:
    """The split holding the n-gram table: `-00002-of-00002` beside `-00001-of-`."""
    import re
    m = re.match(r"(.*)-00001-of-(\d{5})\.gguf$", gguf_path)
    if m is None:
        raise ValueError(f"{gguf_path}: expected the first file of a split GGUF "
                         "(…-00001-of-00002.gguf); its table is in the second")
    return f"{m[1]}-{int(m[2]):05d}-of-{m[2]}.gguf"


def _stamp(path: str) -> dict:
    # A symlink (the table shared between quants) is stamped as its target.
    st = os.stat(path)
    return {"file": os.path.abspath(path), "size": st.st_size, "mtime_ns": st.st_mtime_ns}


def materialize(gguf_path: str, cache_root: Optional[str] = None,
                donor_dir: Optional[str] = None) -> str:
    """Build (once) the model directory the engine loads a Qwen4 GGUF through; return
    it. The same contract as `gguf_pack.materialize` (no weights; a config naming the
    files, the donor's tokenizer files; a name that hashes both files' stamps, so a
    replaced file never inherits warm-prefix checkpoints), for the first split and the
    n-gram table beside it."""
    import gguf

    gguf_path = os.path.abspath(gguf_path)
    table = table_path(gguf_path)
    stamp = {**_stamp(gguf_path), "table": _stamp(table), "schema": _SCHEMA}
    digest = hashlib.sha256(json.dumps(stamp, sort_keys=True).encode()).hexdigest()[:12]
    root = cache_root or os.path.join(os.path.expanduser("~/.cache/chad"), "gguf")
    stem = os.path.splitext(os.path.basename(gguf_path))[0]
    out = os.path.join(root, f"{stem}-{digest}")
    cfg_path = os.path.join(out, "config.json")
    if os.path.isfile(cfg_path):
        return out
    if donor_dir is None:
        from huggingface_hub import snapshot_download
        donor_dir = os.path.join(
            snapshot_download(TOKENIZER_DONOR,
                              allow_patterns=[f"{_DONOR_SUBFOLDER}/{f}" for f in _TOKENIZER_FILES]),
            _DONOR_SUBFOLDER)
    if not os.path.isfile(os.path.join(donor_dir, "tokenizer.json")):
        raise ValueError(f"tokenizer donor {donor_dir} has no tokenizer.json")
    g = read_geometry(gguf.GGUFReader(gguf_path))
    os.makedirs(out, exist_ok=True)
    for name in _TOKENIZER_FILES:
        src = os.path.join(donor_dir, name)
        if os.path.isfile(src):
            gguf_pack._place(src, os.path.join(out, name))
    from importlib.metadata import version
    config = {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "transformers_version": version("transformers"),
        "tie_word_embeddings": False,
        # Generation stops on <|im_end|> and <|endoftext|>.
        "eos_token_id": [g.eos, g.ple_eos],
        "text_config": text_config(g),
        CONFIG_MTP: g.n_mtp,
        _CONFIG_FIELD: stamp,
    }
    tmp = f"{cfg_path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(config, f, indent=1)
    os.replace(tmp, cfg_path)
    log.info("Qwen4 GGUF model directory built at %s for %s", out, gguf_path)
    return out


def load_dir(model_path: str, config: Optional[dict] = None,
             mtp: bool = True,
             progress: Optional[Callable[[str], None]] = None) -> "nn.Module":
    """The model for a directory `materialize()` built: the engine's entry point.
    `mtp=False` leaves the file's MTP block (the drafter) unloaded. `progress` is told,
    in a short phrase, what a first start is doing: the conversion walks ~1,500 tensors
    and then writes a copy the size of the model, minutes on a Mac with nothing on
    screen otherwise."""
    if config is None:
        with open(os.path.join(model_path, "config.json")) as f:
            config = json.load(f)
    if not is_pack(config):
        raise ValueError(f"{model_path} is not a Qwen4 GGUF model directory")
    stamp = config[_CONFIG_FIELD]
    model = _load_repack(model_path, stamp, mtp=mtp)
    if model is not None:
        return model
    say = progress or (lambda _note: None)
    model, slots = _convert(stamp["file"], stamp["table"]["file"], mtp=mtp,
                            progress=say)
    say(f"saving the converted copy ({repack_gb(stamp['file']):.0f} GB, first start only)")
    _save_repack(model_path, model, slots, "bfloat16")
    return model


# The converted model, saved beside its config so later starts skip the conversion
# (row permutations, the float casts, the header walk over ~1,500 tensors). Not
# `weights.safetensors`: chad 2.5.0 shares this cache root, and its pruning deletes
# any file of that name whose directory it cannot read as a 27B pack.
_REPACK = "qwen4.safetensors"
_REPACK_VERSION = 1
_REPACK_HEADROOM = 2 << 30


def repack_gb(gguf_path: str) -> float:
    """What the converted copy adds on disk: the first split's size again (the
    n-gram table is read in place and never copied)."""
    return os.path.getsize(gguf_path) / 1e9


def _skeleton(gguf_path: str, table: Optional[str], dtype, mtp: bool = True):
    """(model, geometry, reader): mlx-lm's qwen4_exp for the file's header with the
    memory-mapped n-gram table in place, every other weight still mlx-lm's default.
    With `mtp`, and an MTP block in the file, the model carries one."""
    import gguf
    import numpy as np
    from mlx_lm.models import qwen4_exp

    from . import mlx_gguf

    reader = gguf.GGUFReader(gguf_path)
    g = read_geometry(reader)
    args = qwen4_exp.ModelArgs(model_type="qwen4_moe", text_config=text_config(g))
    model = qwen4_exp.Model(args)
    _, GGUFNGramTable = _module_classes()
    if mtp and g.n_mtp:
        install_mtp(model)
    install_attention(model)
    # The n-gram table replaces mlx-lm's module before anything evaluates its
    # (lazily initialized) 16 tables.
    treader = gguf.GGUFReader(table or table_path(gguf_path))
    tt = next((t for t in treader.tensors if t.name == _PLE_TABLE), None)
    if tt is None:
        raise ValueError(f"{treader.data.filename}: no {_PLE_TABLE}")
    tq = int(tt.tensor_type)
    if tq not in mlx_gguf.FORMATS:
        raise ValueError(f"n-gram table format {tt.tensor_type.name} is not supported")
    tdata = np.asarray(tt.data).reshape(int(tt.shape[1]), -1)
    for i in g.ple_layers:
        ple = model.model.layers[i].ple
        rebuilt = ple.ple_embedding.head_vocab_sizes
        if list(rebuilt) != list(g.ple_sizes):
            raise ValueError(f"n-gram table sizes {g.ple_sizes} differ from mlx-lm's "
                             f"{rebuilt}: check ngram_vocab_size_base")
        ple.ple_embedding = GGUFNGramTable(
            args.text, ple_layer_index=g.ple_layers.index(i), table=tdata, qtype=tq, g=g,
            dtype=dtype, source=(str(treader.data.filename), int(tt.data_offset)))
    return model, g, reader


def _load_repack(model_path: str, stamp: dict, skeleton: Optional[Callable] = None,
                 mtp: bool = True) -> "Optional[nn.Module]":
    """The model from the saved copy, or None when there is none, it is another
    version's, or it does not fit (the caller converts again and overwrites it).
    `skeleton(gguf_path, table, dtype, mtp)` builds the model the copy fills; None
    means `_skeleton`, from the stamped files. A copy that holds the MTP block loads
    without it when the model has none; one written without it does not fit a model
    that has."""
    import mlx.core as mx

    path = os.path.join(model_path, _REPACK)
    if not os.path.isfile(path):
        return None
    try:
        # SAFETY: mx.load's stub unions .npy/.npz returns; a .safetensors path with
        # return_metadata=True returns (name -> array, name -> string metadata).
        arrays, meta = cast("tuple[dict[str, mx.array], dict[str, str]]",
                            mx.load(path, return_metadata=True))
        head = json.loads(meta["chad_qwen4_repack"])
        if head["version"] != _REPACK_VERSION:
            return None
        slots = {name: gguf_pack.Slot(kind=str(v["kind"]), qtype=int(v["qtype"]),
                                      in_dims=int(v["in_dims"]), out_dims=int(v["out_dims"]))
                 for name, v in head["slots"].items()}
        # The float width the modules were built at (the n-gram table decodes to it).
        dtype = {"bfloat16": mx.bfloat16, "float16": mx.float16,
                 "float32": mx.float32}[head["dtype"]]
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as e:
        log.warning("Qwen4 converted copy at %s unreadable (%s); converting again", path, e)
        return None
    GGUFSwitchLinear, _ = _module_classes()
    GGUFLinear, GGUFEmbedding = gguf_pack._module_classes()
    model, _, _ = (skeleton or _skeleton)(stamp["file"], stamp["table"]["file"], dtype, mtp)
    if not has_mtp(model):
        # Lazily loaded: arrays that are dropped here are never read from disk.
        arrays = {k: v for k, v in arrays.items() if not k.startswith(MTP_PATH)}
        slots = {k: v for k, v in slots.items() if not k.startswith(MTP_PATH)}
    try:
        for name, s in slots.items():
            w = arrays[name + ".weight"]
            if s.kind == "switch":
                module = GGUFSwitchLinear(w, s.qtype, s.in_dims)
            elif s.kind == "embedding":
                module = GGUFEmbedding(w, s.qtype, s.in_dims, dtype)
            else:
                module = GGUFLinear(w, s.qtype, s.in_dims, arrays.get(name + ".gather"))
            gguf_pack._assign(model, name, module)
        model.load_weights(list(arrays.items()), strict=True)
    except (ValueError, KeyError) as e:
        log.warning("Qwen4 converted copy at %s does not fit the model (%s); converting "
                    "again", path, e)
        return None
    model.eval()
    mx.eval(model.parameters())
    log.info("Qwen4 GGUF loaded from its converted copy %s (%s)", path, stamp["file"])
    return model


def _save_repack(model_path: str, model: "nn.Module",
                 slots: "dict[str, gguf_pack.Slot]", dtype: str,
                 version: int = _REPACK_VERSION) -> None:
    """Write the converted model beside its config, by rename so a reader never sees
    half a file. Best effort: without the space for it every start converts, and
    says so. `version` is what the copy says wrote it."""
    import shutil
    from dataclasses import asdict

    import mlx.core as mx
    from mlx.utils import tree_flatten

    arrays = dict(tree_flatten(model.parameters()))
    need = sum(a.nbytes for a in arrays.values())
    _prune_stale_repacks(os.path.dirname(os.path.abspath(model_path)))
    free = shutil.disk_usage(model_path).free
    if free < need + _REPACK_HEADROOM:
        log.warning("Qwen4 converted copy skipped: %.1f GB free at %s, needs %.1f GB; "
                    "every start will convert the file again", free / 1e9, model_path,
                    need / 1e9)
        return
    head = {"version": version, "dtype": dtype,
            "slots": {name: asdict(v) for name, v in slots.items()}}
    final = os.path.join(model_path, _REPACK)
    tmp = os.path.join(model_path, f"qwen4.{os.getpid()}.tmp.safetensors")
    try:
        mx.save_safetensors(tmp, arrays, metadata={"chad_qwen4_repack": json.dumps(head)})
        os.replace(tmp, final)
        log.info("Qwen4 converted copy written: %s (%.1f GB)", final, need / 1e9)
    except OSError as e:
        log.warning("Qwen4 converted copy not written (%s); every start will convert "
                    "again", e)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _prune_stale_repacks(root: str) -> None:
    """Delete the converted copies no load can reach again: a directory whose GGUF or
    table is gone or was replaced, or that an older schema built. Each is the size of
    the model; the small config and tokenizer files stay."""
    for entry in os.scandir(root):
        weights = os.path.join(entry.path, _REPACK)
        if not os.path.isfile(weights):
            continue
        try:
            with open(os.path.join(entry.path, "config.json")) as f:
                stamp = json.load(f)[_CONFIG_FIELD]
            live = (stamp["schema"] == _SCHEMA
                    and _stamp(stamp["file"]) == {k: stamp[k] for k in ("file", "size", "mtime_ns")}
                    and _stamp(stamp["table"]["file"]) == stamp["table"])
        except (OSError, ValueError, KeyError, TypeError):
            live = False
        if not live:
            os.remove(weights)
            log.info("Qwen4 converted copy removed, its file changed or is gone: %s", weights)


def load(gguf_path: str, table: Optional[str] = None,
         dtype: "Optional[mx.Dtype]" = None, mtp: bool = True) -> "nn.Module":
    """mlx-lm's qwen4_exp model around a Qwen4 GGUF (first split) and its n-gram
    table (`table`, default: the second split beside it), converted from the file."""
    return _convert(gguf_path, table, dtype, mtp)[0]


def _convert(gguf_path: str, table: Optional[str] = None,
             dtype: "Optional[mx.Dtype]" = None, mtp: bool = True,
             progress: Optional[Callable[[str], None]] = None,
             ) -> "tuple[nn.Module, dict[str, gguf_pack.Slot]]":
    """The model built from the GGUF itself, and the modules it put in place of
    mlx-lm's (what a saved copy needs to build them again). `progress` hears the
    share of the file's bytes walked so far, in whole percents."""
    import gguf
    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np
    from mlx.utils import tree_flatten

    from . import mlx_gguf

    dtype = dtype or mx.bfloat16
    model, g, reader = _skeleton(gguf_path, table, dtype, mtp)
    drafting = has_mtp(model)
    GGUFSwitchLinear, _ = _module_classes()
    GGUFLinear, GGUFEmbedding = gguf_pack._module_classes()
    slots: dict[str, gguf_pack.Slot] = {}

    want = set(dict(tree_flatten(model.parameters())))
    got: set[str] = set()
    formats: dict[str, int] = {}
    indexer: dict[int, dict[str, "np.ndarray"]] = {}

    def assign(path: str, value) -> None:
        gguf_pack._assign(model, path, value)

    # Bytes, not tensors: the expert stacks are a few hundred MB each and the norms a
    # few KB, so a tensor count would sit near 100% for most of the wall.
    total = sum(int(t.n_bytes) for t in reader.tensors) or 1
    walked = 0
    shown = -1
    for t in reader.tensors:
        if progress is not None:
            pct = 100 * walked // total
            if pct != shown:
                shown = pct
                progress(f"converting for MLX, first start only: {pct}%")
            walked += int(t.n_bytes)
        parts = place(t.name, g)
        if parts is None:
            continue
        if not drafting and (any(p.path.startswith(MTP_PATH) for p in parts)
                             or t.name.startswith(f"blk.{g.n_layers}.")):
            continue
        if not parts:
            if t.name.endswith(_INDEXER):
                layer = int(t.name.split(".")[1])
                indexer.setdefault(layer, {})[t.name.rsplit(".", 2)[1]] = _bf16_rows(t) \
                    if t.tensor_type == gguf.GGMLQuantizationType.BF16 \
                    else np.asarray(t.data, dtype=np.float32)
            continue
        qtype = int(t.tensor_type)
        is_bf16 = t.tensor_type == gguf.GGMLQuantizationType.BF16
        quantized = not is_bf16 and t.tensor_type not in (
            gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16)
        if quantized and qtype not in mlx_gguf.FORMATS:
            raise ValueError(f"{t.name}: unsupported GGUF format {t.tensor_type.name}")
        raw = _bf16_rows(t) if is_bf16 else np.asarray(t.data)
        for p in parts:
            if p.kind == "switch":
                n_exp, out_dims, in_dims = (int(t.shape[2]), int(t.shape[1]), int(t.shape[0]))
                w = mx.array(raw.reshape(n_exp, out_dims, -1))
                assign(p.path, GGUFSwitchLinear(w, qtype, in_dims))
                slots[p.path] = gguf_pack.Slot("switch", qtype, in_dims, out_dims)
                got.add(p.path + ".weight")
                formats[t.tensor_type.name] = formats.get(t.tensor_type.name, 0) + 1
                mx.eval(w)
                continue
            r = raw
            if p.rows is not None:
                r = r[_row_bound(p.rows[0], g, 0) if p.rows[0] else 0:
                      _row_bound(p.rows[1], g, r.shape[0])]
            perm = gguf_pack.row_order(
                gguf_pack.Placement(p.path, p.kind, p.row_perm), g, r.shape[0])
            if perm is not None:
                r = r[perm]
            in_dims = int(t.shape[0])
            kind = p.kind
            if kind == "linear" and not quantized:
                # A few projections ship unquantized (the PLE key and value, BF16).
                if p.col_gather:
                    raise ValueError(f"{t.name}: float projection with an input gather")
                kind = "dense"
            if kind == "linear" or kind == "embedding":
                if not quantized:
                    raise ValueError(f"{t.name}: float {kind} {t.tensor_type.name}")
                w = mx.array(np.ascontiguousarray(r))
                if kind == "embedding":
                    assign(p.path, GGUFEmbedding(w, qtype, in_dims, dtype))
                else:
                    gather = (mx.array(gguf_pack.out_proj_gather(g).astype(np.uint32))
                              if p.col_gather else None)
                    assign(p.path, GGUFLinear(w, qtype, in_dims, gather))
                slots[p.path] = gguf_pack.Slot(kind, qtype, in_dims, int(w.shape[0]))
                formats[t.tensor_type.name] = formats.get(t.tensor_type.name, 0) + 1
                got.add(p.path + ".weight")
                mx.eval(w)
                continue
            if kind == "dense":
                rows = r.reshape(-1, in_dims) if not quantized else r
                if quantized:
                    dense = mlx_gguf.dequantize(mx.array(np.ascontiguousarray(rows)),
                                                qtype, in_dims, mx.float32)
                else:
                    dense = mx.array(rows.astype(np.float32))
                # The router stays float32 (mlx-lm routes in float32); gates go bf16.
                keep32 = p.path.endswith("mlp.gate")
                lin = nn.Linear(in_dims, dense.shape[0], bias=False)
                lin.weight = dense if keep32 else dense.astype(dtype)
                assign(p.path, lin)
                got.add(p.path + ".weight")
                continue
            if quantized:
                raise ValueError(f"{t.name}: quantized {p.kind} tensor")
            v = r.astype(np.float32)
            if p.kind == "a_log":
                assign(p.path, mx.array(np.log(-v)))
                got.add(p.path)
            elif p.kind == "raw":
                assign(p.path, mx.array(v).astype(dtype))
                got.add(p.path)
            elif p.kind == "conv":
                # [channels, taps] (the PLE kernel also carries a unit axis) to mlx's
                # depthwise (C, K, 1).
                v = v.reshape(v.shape[0], -1)
                assign(p.path + ".weight", mx.array(v[:, :, None]).astype(dtype))
                got.add(p.path + ".weight")
            else:
                assign(p.path + ".weight", mx.array(v.reshape(-1)).astype(dtype))
                got.add(p.path + ".weight")

    for layer, pair in indexer.items():
        if set(pair) != {"q_proj", "k_proj"}:
            raise ValueError(f"blk.{layer}: indexer projections {sorted(pair)}")
        qk = np.concatenate([pair["q_proj"], pair["k_proj"]], axis=0)
        owner = f"model.layers.{layer}" if layer < g.n_layers else MTP_PATH + "block"
        path = f"{owner}.self_attn.indexer.index_qk_proj"
        lin = nn.Linear(qk.shape[1], qk.shape[0], bias=False)
        lin.weight = mx.array(qk).astype(dtype)
        assign(path, lin)
        got.add(path + ".weight")

    # The n-gram tables were never parameters to fill.
    want = {k for k in want if ".ple.ple_embedding." not in k}
    missing = want - got
    if missing:
        raise ValueError(f"GGUF left {len(missing)} parameter(s) unset, e.g. "
                         f"{sorted(missing)[:3]}")
    model.eval()
    mx.eval(model.parameters())
    log.info("Qwen4 GGUF loaded: %s, %d layers, formats %s", gguf_path, g.n_layers,
             ", ".join(f"{k}x{v}" for k, v in sorted(formats.items())))
    return model, slots
