"""The engine's cache machinery on Qwen4's cache layout, on a tiny random qwen4_exp.

Qwen4's attention layers cache a pair (`CacheList(KVCache, KVCache)`: keys/values, and
the QSA indexer's raw keys with each block's pooled key written in place at the
block's last row) where the 27B kept one KVCache, and its recurrent layers carry up to
four arrays (two more on a PLE layer: its conv state and the n-gram context). The
rollback the engine does on a hybrid cache (restore the recurrent arrays by reference,
trim the attention rows, feed the agreed-on tokens again) has to hold on that layout,
past the indexer's budget, where attention reads only the picked blocks.

No weights: the model is mlx-lm's own graph at toy sizes, so this runs wherever mlx-lm
has `qwen4_exp`.
"""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
qwen4_exp = pytest.importorskip("mlx_lm.models.qwen4_exp")

from mlx_lm.models import cache as cache_utils  # noqa: E402

from chad import gguf_qwen4  # noqa: E402
from chad.engine import Engine  # noqa: E402

BUDGET = 32          # the indexer's token budget: sparse selection starts past it
VOCAB = 96


def _text_config() -> dict:
    g = gguf_qwen4.Geometry(
        n_layers=8, hidden=32, n_heads=4, n_kv_heads=2, head_dim=16, k_heads=2, v_heads=4,
        k_head_dim=8, v_head_dim=8, conv_kernel=4,
        layer_types=("linear_attention",) * 3 + ("full_attention",)
        + ("linear_attention",) * 3 + ("full_attention",),
        rope_theta=1e4, rope_sections=(4, 2, 2, 0), rope_dims=8, rms_eps=1e-6,
        context=4096, vocab=VOCAB, eos=7, experts=8, experts_used=2, expert_ff=16,
        shared_ff=16, hc=4, hc_rank=8, idx_heads=2, idx_head_dim=8, idx_budget=BUDGET,
        idx_ratio=4, ple_layers=(0, 5), ngram=3, heads_per_ngram=2, ple_conv_kernel=4,
        ple_eos=5, ple_row_dim=8, ple_multipliers=(3, 5, 7), ple_offsets=(0, 11, 24, 41),
        ple_sizes=(11, 13, 17, 19))
    cfg = gguf_qwen4.text_config(g)
    cfg["ngram_vocab_size_base"] = 11          # 16 tables of ~10M rows otherwise
    return cfg


@pytest.fixture(scope="module")
def tiny():
    mx.random.seed(0)
    model = qwen4_exp.Model(qwen4_exp.ModelArgs(model_type="qwen4_moe",
                                                text_config=_text_config()))
    model.eval()
    mx.eval(model.parameters())
    return model


def _engine(model, tmp_path=None) -> Engine:
    """An Engine around an already-built model: `load()` wants a model directory."""
    eng = object.__new__(Engine)
    eng.model = model
    eng.kv_bits = None
    eng.cache_dir = str(tmp_path) if tmp_path is not None else None
    eng.kv_cache_max_bytes = 0
    eng.max_context = None
    eng.effective_ctx = 4096
    eng.model_id = "tiny-qwen4"
    eng._cached_ids = []
    eng._rewind_snap = None
    eng._warm_prefix_ids = None
    eng._warm_head_ids = None
    eng._is_moe = True
    eng._n_attn_heads = 4
    eng._qwen4 = True
    eng._reset_cache()
    return eng


def _ids(n: int, seed: int) -> list:
    return np.random.default_rng(seed).integers(8, VOCAB, size=n).tolist()


def _next_logits(eng: Engine, token: int) -> np.ndarray:
    """The logits after feeding `token` on top of the live cache (one decode step)."""
    out = eng.model(mx.array([[token]], dtype=mx.uint32), cache=eng._cache)
    return np.asarray(out[0, -1].astype(mx.float32))


def _fresh_logits(model, ids: list) -> np.ndarray:
    """The same step on a cache that read `ids[:-1]` once, in order, in one chunk."""
    eng = _engine(model)
    eng._prefill(ids[:-1], chunk=len(ids))
    return _next_logits(eng, ids[-1])


def test_the_cache_is_the_layout_the_rollback_is_written_for(tiny):
    eng = _engine(tiny)
    kinds = [type(c).__name__ for c in eng._cache]
    assert kinds == ["ArraysCache"] * 3 + ["CacheList"] + ["ArraysCache"] * 3 + ["CacheList"]
    assert [len(c.cache) for c in eng._cache if isinstance(c, cache_utils.ArraysCache)] \
        == [4, 2, 2, 2, 4, 2]                  # a PLE layer adds two arrays
    assert not eng._trimmable                  # the recurrent layers cannot trim
    assert eng._pld_hybrid                     # ...but the hybrid rollback applies
    assert len(eng._attention_leaves()) == 4   # two per attention layer


def test_prefill_in_chunks_matches_one_pass_past_the_indexer_budget(tiny):
    ids = _ids(4 * BUDGET, seed=1)
    eng = _engine(tiny)
    eng._prefill(ids[:-1], chunk=24)           # crosses the budget inside a chunk
    assert [c.offset for c in eng._attention_leaves()] == [len(ids) - 1] * 4
    got = _next_logits(eng, ids[-1])
    want = _fresh_logits(tiny, ids)
    assert np.allclose(got, want, atol=2e-4), np.abs(got - want).max()


@pytest.mark.parametrize("snap_at,keep", [
    (3 * BUDGET, 3 * BUDGET + 9),      # rewind inside the sparse regime, re-feed 9
    (BUDGET - 6, BUDGET + 10),         # the snapshot sits before the budget
    (3 * BUDGET + 2, 3 * BUDGET + 2),  # mid-block snapshot, nothing to re-feed
])
def test_rewind_lands_on_the_state_a_fresh_prefill_reaches(tiny, snap_at, keep):
    """A turn that diverges after `keep` tokens: the cache read `first`, the next
    prompt agrees with it only through `keep`. `_sync_to` must rewind to the snapshot,
    re-feed up to `keep`, and leave exactly the state of reading `target[:keep]`."""
    first = _ids(4 * BUDGET, seed=2)
    target = first[:keep] + _ids(20, seed=3)
    eng = _engine(tiny)
    eng._prefill(first[:snap_at], chunk=40)
    eng._cached_ids = first[:snap_at]
    eng._take_rewind_snapshot(snap_at)
    assert eng._rewind_snap is not None
    eng._prefill(first[snap_at:], chunk=1)     # decode steps: the S=1 path
    eng._cached_ids = list(first)

    common = eng._sync_to(target)
    assert common == keep and eng._cached_ids == target[:keep]
    assert [c.offset for c in eng._attention_leaves()] == [keep] * 4
    eng._prefill(target[keep:-1], chunk=16)
    got = _next_logits(eng, target[-1])
    want = _fresh_logits(tiny, target)
    assert np.allclose(got, want, atol=2e-4), np.abs(got - want).max()
    assert int(got.argmax()) == int(want.argmax())


def test_a_divergence_before_the_snapshot_rebuilds(tiny):
    first = _ids(3 * BUDGET, seed=4)
    eng = _engine(tiny)
    eng._prefill(first, chunk=40)
    eng._cached_ids = list(first)
    eng._take_rewind_snapshot(len(first) - 4)   # stale position, but after the split
    eng._rewind_snap["pos"] = len(first) - 4
    target = first[:10] + _ids(12, seed=5)
    assert eng._sync_to(target) == 0            # no rewind point that early: rebuilt
    assert eng._cached_ids == [] and eng._attention_leaves()[0].offset == 0


def test_a_failed_chunk_rolls_back_to_the_rows_before_it(tiny):
    """The pre-chunk snapshot a Metal OOM is recovered from: the pair's members hold
    the offsets, so the snapshot has to reach inside the pair."""
    ids = _ids(3 * BUDGET, seed=6)
    eng = _engine(tiny)
    eng._prefill(ids[:70], chunk=70)
    snap = eng._snapshot_cache_refs()
    assert snap is not None
    eng._prefill(_ids(20, seed=7), chunk=20)    # the chunk that "failed"
    eng._restore_cache_refs(snap)
    assert [c.offset for c in eng._attention_leaves()] == [70] * 4
    eng._prefill(ids[70:-1], chunk=16)
    got = _next_logits(eng, ids[-1])
    want = _fresh_logits(tiny, ids)
    assert np.allclose(got, want, atol=2e-4), np.abs(got - want).max()


def test_a_checkpoint_round_trips_the_pairs_and_the_ngram_context(tiny, tmp_path):
    ids = _ids(3 * BUDGET, seed=8)
    eng = _engine(tiny, tmp_path)
    eng._prefill(ids[:-1], chunk=40)
    eng._cached_ids = ids[:-1]
    path = eng._ckpt_path(ids[:-1])
    assert eng._save_ckpt(path)

    other = _engine(tiny, tmp_path)
    assert other._load_ckpt(path, ids[:-1])
    assert other._pld_hybrid and other._cached_ids == ids[:-1]
    assert [c.offset for c in other._attention_leaves()] == [len(ids) - 1] * 4
    got = _next_logits(other, ids[-1])
    want = _next_logits(eng, ids[-1])
    assert np.allclose(got, want, atol=1e-5), np.abs(got - want).max()


def test_kv_bytes_per_token_counts_both_members_of_each_pair(tiny):
    eng = _engine(tiny)
    measured = eng._measure_kv_bytes_per_token()
    # 2 attention layers x (2 kv heads x 16 dims + 1 indexer head x 8 dims) x K and V,
    # in this model's float32.
    assert measured == 2 * (2 * 16 + 8) * 2 * 4
    assert gguf_qwen4.kv_bytes_per_token(_text_config()) == measured / 2   # fp16


def test_kv_quantization_is_refused_on_qwen4(tiny):
    eng = _engine(tiny)
    eng.kv_bits = 8
    eng._resolve_kv_bits(True)
    assert eng.kv_bits is None


def _tokenizer(eos: list):
    """mlx-lm's tokenizer wrapper over a word-level vocabulary of the model's size."""
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    from mlx_lm.tokenizer_utils import TokenizerWrapper

    vocab = {f"t{i}": i for i in range(VOCAB)}
    raw = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="t0"))
    raw.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="t0",
                                                eos_token=f"t{eos[0]}")
    return TokenizerWrapper(fast, eos_token_ids=eos)


def _generating_engine(model, eos: list) -> Engine:
    eng = _engine(model)
    eng.tok = _tokenizer(eos)
    eng.temp, eng.min_p, eng.top_p, eng.top_k = 0.0, 0.0, 0.0, 0
    eng.presence_penalty = 0.0
    eng.prompt_lookup = False
    eng.pld_wide = False
    eng._dflash = None
    eng._scr_last, eng._scr_s = (0, 0), 0.0
    return eng


@pytest.mark.parametrize("stop", ["max_tokens", "eos"])
def test_generate_leaves_one_cache_row_per_ledger_token(tiny, stop):
    """`generate()` records `prompt + generated` as resident. mlx-lm's loop has to
    leave exactly that many rows however the turn ends, or the next turn's rewind and
    trim are off by one, and the turn after reads a cache that is not its prompt."""
    prompt = _ids(BUDGET + 5, seed=9)
    free = _generating_engine(tiny, eos=[7])
    _, stats = free.generate(list(prompt), max_tokens=6)
    assert stats.generated_tokens == 6
    eng = free
    if stop == "eos":
        # Stop on the third token the model emits.
        eng = _generating_engine(tiny, eos=[stats.gen_ids[2]])
        _, stats = eng.generate(list(prompt), max_tokens=6)
        assert stats.generated_tokens <= 3
    rows = [c.offset for c in eng._attention_leaves()]
    assert rows == [len(eng._cached_ids)] * 4, (rows, len(eng._cached_ids))

    # The next turn extends the transcript: only the new tokens are read, and the
    # step after them matches a cache that read the whole transcript once.
    follow = eng._cached_ids + _ids(10, seed=10)
    assert eng._sync_to(follow) == len(eng._cached_ids)
    eng._prefill(follow[len(eng._cached_ids):-1], chunk=16)
    got = _next_logits(eng, follow[-1])
    want = _fresh_logits(tiny, follow)
    assert np.allclose(got, want, atol=2e-4), np.abs(got - want).max()
