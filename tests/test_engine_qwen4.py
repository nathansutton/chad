"""The engine's cache machinery on Qwen4's cache layout, on a tiny random qwen4_exp.

Qwen4's attention layers cache a pair (`CacheList(KVCache, KVCache)`: keys/values, and
the QSA indexer's raw keys with each block's pooled key written in place at the
block's last row) where the 27B kept one KVCache, and its recurrent layers carry up to
four arrays (two more on a PLE layer: its conv state and the n-gram context). The
rollback the engine does on a hybrid cache (restore the recurrent arrays by reference,
trim the attention rows, feed the agreed-on tokens again) has to hold on that layout,
past the indexer's budget, where attention reads only the picked blocks.

Every test runs twice: on the fp16 cache and on the 8-bit one (`QuantizedKVCache` as
the pair's first member, read by `gguf_qwen4`'s attention). Both sides of a comparison
use the same width, so the bounds are the same: what a token reads does not depend on
chunking in either.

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
# How `_engine` builds its caches, set per test below: the attention width, and
# whether the cache carries the MTP block's entries (its pair and the held residual).
_KV = {"bits": None, "mtp": False}


@pytest.fixture(autouse=True, params=[(None, False), (8, False), (None, True), (8, True)],
                ids=["fp16", "q8", "fp16-mtp", "q8-mtp"])
def cache_kind(request):
    _KV["bits"], _KV["mtp"] = request.param
    yield request.param
    _KV["bits"], _KV["mtp"] = None, False


def _leaves() -> int:
    """Row-per-token caches: two per attention layer, and the MTP block's two."""
    return 6 if _KV["mtp"] else 4


def _text_config() -> dict:
    g = gguf_qwen4.Geometry(
        n_layers=8, hidden=32, n_heads=4, n_kv_heads=2, head_dim=64, k_heads=2, v_heads=4,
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
    gguf_qwen4.install_mtp(model)        # also installs the quantized-cache attention
    model.eval()
    mx.eval(model.parameters())
    return model


def _engine(model, tmp_path=None) -> Engine:
    """An Engine around an already-built model: `load()` wants a model directory."""
    eng = object.__new__(Engine)
    eng.model = model
    eng.kv_bits = _KV["bits"]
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
    eng._mtp = _KV["mtp"]
    eng.mtp_num_draft = 3
    eng._dflash_ladder = [1.0, 1.5, 1.9, 2.3, 2.7, 3.1, 3.5, 3.9]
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
    layers = ["ArraysCache"] * 3 + ["CacheList"] + ["ArraysCache"] * 3 + ["CacheList"]
    mtp = ["CacheList", "ArraysCache"] if _KV["mtp"] else []
    assert kinds == layers + mtp
    assert [len(c.cache) for c in eng._cache if isinstance(c, cache_utils.ArraysCache)] \
        == [4, 2, 2, 2, 4, 2] + ([1] if _KV["mtp"] else [])   # a PLE layer adds two
    assert not eng._trimmable                  # the recurrent layers cannot trim
    assert eng._pld_hybrid                     # ...but the hybrid rollback applies
    leaves = eng._attention_leaves()
    assert len(leaves) == _leaves()
    first = "QuantizedKVCache" if _KV["bits"] else "KVCache"
    assert [type(c).__name__ for c in leaves] == [first, "KVCache"] * (_leaves() // 2)


def test_prefill_in_chunks_matches_one_pass_past_the_indexer_budget(tiny):
    ids = _ids(4 * BUDGET, seed=1)
    eng = _engine(tiny)
    eng._prefill(ids[:-1], chunk=24)           # crosses the budget inside a chunk
    assert [c.offset for c in eng._attention_leaves()] == [len(ids) - 1] * _leaves()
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
    assert [c.offset for c in eng._attention_leaves()] == [keep] * _leaves()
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
    if _KV["bits"]:
        # No snapshot over a quantized cache (holding its buffers makes every chunk
        # copy them): a failed chunk is recovered by a replay instead, below.
        assert snap is None
        return
    assert snap is not None
    eng._prefill(_ids(20, seed=7), chunk=20)    # the chunk that "failed"
    eng._restore_cache_refs(snap)
    assert [c.offset for c in eng._attention_leaves()] == [70] * _leaves()
    eng._prefill(ids[70:-1], chunk=16)
    got = _next_logits(eng, ids[-1])
    want = _fresh_logits(tiny, ids)
    assert np.allclose(got, want, atol=2e-4), np.abs(got - want).max()


def test_a_failed_chunk_without_a_snapshot_is_replayed(tiny):
    ids = _ids(3 * BUDGET, seed=11)
    eng = _engine(tiny)
    eng._prefill(ids[:40], chunk=40)
    eng._cached_ids = ids[:40]
    bound = eng._cache
    eng._prefill(ids[40:60], chunk=20)
    eng._prefill(_ids(20, seed=12), chunk=20)   # the chunk that "failed"
    assert eng._replay_after_oom(ids[40:60], chunk=8) == 20
    assert eng._cache is bound                  # rebuilt inside the list callers hold
    assert [c.offset for c in eng._attention_leaves()] == [60] * _leaves()
    eng._prefill(ids[60:-1], chunk=16)
    got = _next_logits(eng, ids[-1])
    want = _fresh_logits(tiny, ids)
    assert np.allclose(got, want, atol=2e-4), np.abs(got - want).max()


def test_reserving_rows_grows_the_quantized_buffers_once(tiny):
    eng = _engine(tiny)
    assert eng._reserve_kv(1000) is (not _KV["bits"])   # nothing to size yet, if quantized
    eng._prefill(_ids(10, seed=13), chunk=10)
    assert eng._reserve_kv(1000)
    quantized = [c for c in eng._attention_leaves()
                 if isinstance(c, cache_utils.QuantizedKVCache)]
    assert len(quantized) == (_leaves() // 2 if _KV["bits"] else 0)
    for c in quantized:
        assert c.offset == 10 and c.keys[0].shape[-2] == 1024


def test_the_quantized_cache_reads_what_the_fp16_one_does(tiny):
    """8-bit rows against fp16 ones, through prefill (the layer dequantized once) and
    through decode steps (the picked rows gathered packed): close, and nowhere near
    what a wrong row would give."""
    if not _KV["bits"]:
        pytest.skip("compares the two widths; runs once, from the 8-bit side")
    ids = _ids(4 * BUDGET, seed=14)
    q8 = _engine(tiny)
    q8._prefill(ids[:2 * BUDGET], chunk=24)
    q8._prefill(ids[2 * BUDGET:-1], chunk=1)
    got = _next_logits(q8, ids[-1])
    _KV["bits"] = None
    want = _fresh_logits(tiny, ids)
    other = _fresh_logits(tiny, ids[:-9] + _ids(9, seed=15))
    err = np.abs(got - want).max()
    assert err < 0.1 * np.abs(other - want).max(), (err, np.abs(other - want).max())
    assert np.corrcoef(got, want)[0, 1] > 0.999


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
    assert [c.offset for c in other._attention_leaves()] == [len(ids) - 1] * _leaves()
    got = _next_logits(other, ids[-1])
    want = _next_logits(eng, ids[-1])
    assert np.allclose(got, want, atol=1e-5), np.abs(got - want).max()


def test_kv_bytes_per_token_counts_both_members_of_each_pair(tiny):
    eng = _engine(tiny)
    measured = eng._measure_kv_bytes_per_token()
    pairs = _leaves() // 2                     # attention layers, and the MTP block
    # The indexer pair, either way: 8 dims x raw and pooled, float32 here.
    indexer = pairs * 8 * 2 * 4
    if _KV["bits"]:
        # 2 kv heads x K and V, each row 64 one-byte values and one group's scale and
        # bias (float32 here).
        assert measured == pairs * 2 * 2 * (64 + 2 * 4) + indexer
        return
    assert measured == pairs * 2 * 2 * 64 * 4 + indexer
    assert gguf_qwen4.kv_bytes_per_token(_text_config(), mtp=_KV["mtp"]) == measured / 2


def test_the_estimate_counts_a_scale_and_bias_per_group():
    cfg = _text_config()
    fp16 = gguf_qwen4.kv_bytes_per_token(cfg)
    q8 = gguf_qwen4.kv_bytes_per_token(cfg, 8)
    assert gguf_qwen4.kv_bytes_per_token(cfg, 8, mtp=True) == q8 * 3 / 2   # a third layer
    # Keys and values: 2 layers x 2 heads x 64 dims x K and V = 512 values; the indexer
    # pair is 2 layers x 8 dims x 2 x fp16 = 64 bytes either way.
    assert fp16 == 512 * 2 + 64
    assert q8 == 512 * (1 + 4 / 64) + 64


def test_kv_quantization_is_on_by_default_and_can_be_turned_off(tiny):
    eng = _engine(tiny)
    eng.kv_bits = None
    eng._resolve_kv_bits(False)
    assert eng.kv_bits == 8
    eng.kv_bits = 0
    eng._resolve_kv_bits(False)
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
    eng.dflash_adaptive = True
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
    assert rows == [len(eng._cached_ids)] * _leaves(), (rows, len(eng._cached_ids))

    # The next turn extends the transcript: only the new tokens are read, and the
    # step after them matches a cache that read the whole transcript once.
    follow = eng._cached_ids + _ids(10, seed=10)
    assert eng._sync_to(follow) == len(eng._cached_ids)
    eng._prefill(follow[len(eng._cached_ids):-1], chunk=16)
    got = _next_logits(eng, follow[-1])
    want = _fresh_logits(tiny, follow)
    assert np.allclose(got, want, atol=2e-4), np.abs(got - want).max()


# ------------------------------------------------------------- the converted copy

def _stamped_dir(tmp_path, name: str = "pack"):
    """A model directory as `materialize()` leaves it (config naming two stamped
    files), and that config's stamp."""
    import json
    files = {}
    for part in ("first", "table"):
        f = tmp_path / f"{name}-{part}.gguf"
        f.write_bytes(part.encode())
        files[part] = gguf_qwen4._stamp(str(f))
    stamp = {**files["first"], "table": files["table"], "schema": gguf_qwen4._SCHEMA}
    d = tmp_path / name
    d.mkdir()
    (d / "config.json").write_text(json.dumps({gguf_qwen4._CONFIG_FIELD: stamp}))
    return d, stamp


def _unconverted(gguf_path, table, dtype, mtp):
    """A skeleton with other weights: what a load from the copy starts from, so only
    the copy can make it compute what the saved model does."""
    mx.random.seed(99)
    model = qwen4_exp.Model(qwen4_exp.ModelArgs(model_type="qwen4_moe",
                                                text_config=_text_config()))
    gguf_qwen4.install_attention(model)
    return model, None, None


def test_the_converted_copy_loads_back_as_the_same_model(tiny, tmp_path):
    d, stamp = _stamped_dir(tmp_path)
    gguf_qwen4._save_repack(str(d), tiny, {}, "float32")
    assert (d / gguf_qwen4._REPACK).is_file()
    assert [p.name for p in d.iterdir() if "tmp" in p.name] == []
    back = gguf_qwen4._load_repack(str(d), stamp, _unconverted)
    assert back is not None
    ids = mx.array([_ids(BUDGET + 8, seed=20)], dtype=mx.uint32)
    assert np.array_equal(np.asarray(back(ids)), np.asarray(tiny(ids)))


def test_a_copy_from_another_version_or_a_damaged_one_converts_again(tiny, tmp_path):
    d, stamp = _stamped_dir(tmp_path)

    def load():
        return gguf_qwen4._load_repack(str(d), stamp, _unconverted)

    assert load() is None                                          # none written yet
    gguf_qwen4._save_repack(str(d), tiny, {}, "float32",
                            version=gguf_qwen4._REPACK_VERSION + 1)
    assert load() is None                                          # another version's
    gguf_qwen4._save_repack(str(d), tiny, {}, "float32")
    assert load() is not None
    (d / gguf_qwen4._REPACK).write_bytes(b"not safetensors")
    assert load() is None                                          # unreadable


def test_writing_a_copy_removes_the_ones_no_load_can_reach(tiny, tmp_path):
    import os
    live, _ = _stamped_dir(tmp_path, "live")
    stale, stale_stamp = _stamped_dir(tmp_path, "stale")
    gguf_qwen4._save_repack(str(stale), tiny, {}, "float32")
    assert (stale / gguf_qwen4._REPACK).is_file()
    # The stale directory's GGUF is replaced: its name hash no longer leads there.
    os.utime(stale_stamp["file"], ns=(1, 1))
    # A 27B pack's weights in the same cache root are not Qwen4's to delete.
    other = tmp_path / "27b"
    other.mkdir()
    (other / "weights.safetensors").write_bytes(b"x")
    gguf_qwen4._save_repack(str(live), tiny, {}, "float32")
    assert (live / gguf_qwen4._REPACK).is_file()
    assert not (stale / gguf_qwen4._REPACK).exists()
    assert (stale / "config.json").is_file()
    assert (other / "weights.safetensors").is_file()


# ------------------------------------------------------------- MTP drafting

def _mtp_only():
    if not _KV["mtp"]:
        pytest.skip("drafting needs the MTP block's cache entries")


def _plain_ids(model, prompt: list, n: int) -> list:
    """What greedy decoding without a drafter emits: the reference every drafted run
    has to reproduce."""
    _KV["mtp"] = False
    try:
        eng = _generating_engine(model, eos=[7])
        return list(eng.generate(list(prompt), max_tokens=n)[1].gen_ids)
    finally:
        _KV["mtp"] = True


def _oracle(truth: list, right: list):
    """A drafter whose proposals are the true continuation where `right[i]` (cycled
    per drafted position) and a wrong token elsewhere, through the MTP drafter's own
    bookkeeping: the block still runs and its rows are still written and trimmed."""
    from chad.engine import _MTPDrafter

    class Oracle(_MTPDrafter):
        drafted = 0
        emitted = 0          # tokens committed before this round's pending token

        def propose(self, k, y_val, rng):
            ids, q_rows = super().propose(k, y_val, rng)
            at = len(self.eng._seen)        # the pending token is truth[at - 1]
            out = []
            for j in range(k):
                good = right[Oracle.drafted % len(right)]
                Oracle.drafted += 1
                want = truth[at + j] if at + j < len(truth) else 7
                out.append(mx.array(want if good else (want + 1) % VOCAB or 8))
            return out, q_rows

    return Oracle


@pytest.mark.parametrize("right", [
    [True],                          # every draft accepted: whole rounds commit
    [False],                         # every draft rejected: a rollback every round
    [True, True, False, True, False],   # partial accepts, the re-feed of a prefix
])
def test_drafted_decoding_emits_what_plain_decoding_does(tiny, right):
    _mtp_only()
    prompt = _ids(BUDGET + 5, seed=30)
    truth = _plain_ids(tiny, prompt, 18)
    eng = _generating_engine(tiny, eos=[7])
    _, stats = eng._generate_spec(list(prompt), 18, None, None,
                                  drafter_cls=_oracle(truth, right))
    assert list(stats.gen_ids) == truth
    assert stats.draft_proposed > 0
    if all(right):
        assert stats.draft_accepted == stats.draft_proposed
        assert stats.forwards < len(truth)          # fewer forwards than tokens
    elif not any(right):
        assert stats.draft_accepted == 0
    else:
        assert 0 < stats.draft_accepted < stats.draft_proposed
    rows = [c.offset for c in eng._attention_leaves()]
    assert rows == [len(eng._cached_ids)] * _leaves(), (rows, len(eng._cached_ids))

    # The block's rows and held residual are those of a cache that read the same
    # tokens once: its next draft is the same.
    def draft_logits(e):
        mtp, inner = e.model.model.mtp, e.model.model
        res = mtp(inner.embed_tokens(mx.array([[9]], dtype=mx.uint32)), e._cache[-1][0],
                  e._cache[-2])
        return np.asarray(e.model.lm_head(mtp.head(res))[0, -1].astype(mx.float32))

    fresh = _engine(tiny)
    fresh._prefill(eng._cached_ids, chunk=len(eng._cached_ids))
    got, want = draft_logits(eng), draft_logits(fresh)
    assert np.allclose(got, want, atol=2e-4), np.abs(got - want).max()


def test_the_blocks_own_drafts_are_verified_like_any_other(tiny):
    """The real drafter (random weights here, so it is nearly always wrong): greedy
    output is still plain decoding's, and the policy stops paying for drafts."""
    _mtp_only()
    prompt = _ids(BUDGET + 5, seed=31)
    truth = _plain_ids(tiny, prompt, 24)
    eng = _generating_engine(tiny, eos=[7])
    _, stats = eng.generate(list(prompt), max_tokens=24)
    assert list(stats.gen_ids) == truth
    assert stats.draft_proposed > 0
    assert stats.draft_proposed < 3 * 24            # it did not draft the cap all turn


def test_sampled_drafting_keeps_the_ledger(tiny):
    _mtp_only()
    prompt = _ids(BUDGET + 5, seed=32)
    eng = _generating_engine(tiny, eos=[7])
    eng.temp, eng.top_k, eng.top_p = 1.0, 20, 0.95
    _, stats = eng.generate(list(prompt), max_tokens=16)
    assert 0 < stats.generated_tokens <= 16
    rows = [c.offset for c in eng._attention_leaves()]
    assert rows == [len(eng._cached_ids)] * _leaves(), (rows, len(eng._cached_ids))


def test_a_cache_without_the_blocks_entries_takes_mlx_lms_forward(tiny):
    """The same model with a layers-only cache list (CHAD_NO_MTP at load builds one):
    the stock forward, and no drafting."""
    if _KV["mtp"]:
        pytest.skip("the layers-only cache is the other half of the matrix")
    eng = _generating_engine(tiny, eos=[7])
    assert len(eng._cache) == len(tiny.layers)
    _, stats = eng.generate(_ids(BUDGET + 5, seed=33), max_tokens=6)
    assert stats.generated_tokens == 6 and stats.draft_proposed == 0
