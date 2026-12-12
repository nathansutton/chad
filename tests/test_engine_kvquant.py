"""Engine glue for the quantized-from-start KV cache (follow-on):
the kv_bits auto-gate, the QuantizedKVCache cache build, per-token byte
accounting, trim, and the turn-boundary rewind — all on the tiny synthetic
qwen3_5 hybrid from test_mlx_fastpath (no downloaded weights)."""

import importlib.util
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

# The module under test targets the Qwen3.8-27B graph as mlx-lm 0.31 laid it out.
pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("mlx_lm.models.rope_utils") is None,
    reason="27B kernel stack: written against mlx-lm 0.31's layout, which the pinned "
    "mlx-lm no longer has (see gguf_pack.LEGACY_MODEL_MESSAGE)")

from mlx_lm.models import cache as cache_utils  # noqa: E402

from chad.engine import Engine  # noqa: E402
from test_mlx_fastpath import TINY_CFG  # noqa: E402


def build_tiny():
    """test_mlx_fastpath's tiny hybrid, but with head_dim 64 — the smallest
    the QuantizedKVCache supports (its group_size-64 quantization needs the
    last axis divisible by 64)."""
    import copy

    import mlx.nn as nn
    from mlx_lm.models.qwen3_5 import Model, ModelArgs

    cfg = copy.deepcopy(TINY_CFG)
    cfg["text_config"]["head_dim"] = 64
    mx.random.seed(0)
    model = Model(ModelArgs.from_dict(cfg))
    nn.quantize(model, group_size=64, bits=4)
    model.eval()
    return model


def _bare_engine(model=None, kv_bits=None):
    eng = object.__new__(Engine)  # bypass __init__ (no weights to load)
    eng.model = model
    eng.kv_bits = kv_bits
    eng._cached_ids = []
    eng._rewind_snap = None
    return eng


# ---- _resolve_kv_bits (pure shape logic, no model) --------------------------

def _resolve(head_dim, n_heads, n_kv_heads, kv_bits, qsdpa_ok=True):
    eng = _bare_engine(kv_bits=kv_bits)
    eng._n_attn_heads = n_heads
    eng._n_kv_heads = n_kv_heads
    eng._head_dim = head_dim
    eng._resolve_kv_bits(qsdpa_ok)
    return eng.kv_bits


def test_kv_bits_auto_defaults_on_for_covered_shapes():
    assert _resolve(256, 16, 2, None) == 8      # 35B: gqa 8
    assert _resolve(256, 16, 4, None) == 8      # 9B: gqa 4
    assert _resolve(128, 16, 2, None) is None   # wrong head_dim
    assert _resolve(256, 16, 8, None) is None   # gqa 2
    assert _resolve(256, 16, 0, None) is None   # shape unknown
    assert _resolve(256, 16, 2, None, qsdpa_ok=False) is None  # kernel absent


def test_kv_bits_explicit_wins():
    assert _resolve(256, 16, 2, 0) is None      # forced off
    assert _resolve(128, 16, 2, 8) == 8         # forced on, uncovered: honored



# ---- cache build / accounting / trim / rewind on the tiny hybrid -----------

@pytest.fixture(scope="module")
def tiny():
    return build_tiny()


def _loaded_engine(tiny, kv_bits):
    eng = _bare_engine(model=tiny, kv_bits=kv_bits)
    eng._reset_cache()
    return eng


def test_reset_cache_quantizes_attention_layers_only(tiny):
    eng = _loaded_engine(tiny, kv_bits=8)
    kinds = [type(c) for c in eng._cache]
    assert cache_utils.QuantizedKVCache in kinds
    assert cache_utils.ArraysCache in kinds       # GDN layers untouched
    assert cache_utils.KVCache not in kinds
    # the hybrid rollback machinery must still classify as recoverable
    assert eng._pld_hybrid is True
    assert eng._trimmable is False

    fp16 = _loaded_engine(tiny, kv_bits=None)
    assert cache_utils.QuantizedKVCache not in [type(c) for c in fp16._cache]


def test_quantized_prefill_and_kv_bytes_accounting(tiny):
    from chad import mlx_qsdpa
    mlx_qsdpa.install()

    q8 = _loaded_engine(tiny, kv_bits=8)
    fp16 = _loaded_engine(tiny, kv_bits=None)
    b_q8 = q8._measure_kv_bytes_per_token()
    b_fp = fp16._measure_kv_bytes_per_token()
    assert b_q8 > 0 and b_fp > 0
    # 8-bit + scales/biases is ~0.53x of an fp16 cache and ~0.28x of the fp32
    # cache this tiny model runs — either way, well under 0.7x
    assert 0.2 * b_fp < b_q8 < 0.7 * b_fp


def test_trim_and_rewind_on_quantized_cache(tiny):
    from chad import mlx_qsdpa
    mlx_qsdpa.install()

    eng = _loaded_engine(tiny, kv_bits=8)
    base = [7, 12, 33, 8, 91, 40, 55, 2, 19, 77, 30, 4]
    fed = eng._prefill(list(base), chunk=6)
    assert fed == len(base)
    eng._cached_ids = list(base)
    eng._take_rewind_snapshot(len(base))
    assert eng._rewind_snap is not None and eng._rewind_snap["pos"] == len(base)

    extra = [64, 25, 3, 88]
    eng._prefill(list(extra), chunk=4)
    eng._cached_ids = base + extra
    qkv = [c for c in eng._cache
           if isinstance(c, cache_utils.QuantizedKVCache)]
    assert all(c.offset == len(base) + len(extra) for c in qkv)

    # rewind to the snapshot point exactly
    assert eng._rewind_to(base + extra, len(base)) == len(base)
    assert eng._cached_ids == base
    assert all(c.offset == len(base) for c in qkv)

    # and the cache still works: prefill something new on top
    assert eng._prefill([5, 6], chunk=2) == 2
    assert all(c.offset == len(base) + 2 for c in qkv)


def test_ckpt_path_keyed_by_kv_mode(tiny):
    a = _bare_engine(model=tiny, kv_bits=8)
    b = _bare_engine(model=tiny, kv_bits=None)
    a.model_id = b.model_id = "m"
    a.cache_dir = b.cache_dir = "/tmp/x"
    ids = [1, 2, 3]
    assert a._ckpt_path(ids) != b._ckpt_path(ids)


def test_warm_prefix_roundtrip_and_mode_isolation(tiny, tmp_path):
    """A quantized session's warm-prefix checkpoint must round-trip (hit on a
    fresh same-mode engine, restoring QuantizedKVCache layers and the hybrid
    rollback classification) and must NOT be loaded by an fp16 session."""
    def make(kv_bits):
        eng = _bare_engine(model=tiny, kv_bits=kv_bits)
        eng.model_id = "tiny"
        eng.cache_dir = str(tmp_path)
        eng.kv_cache_max_bytes = 0
        eng._warm_prefix_ids = None
        eng._reset_cache()
        return eng

    ids = [5, 9, 3, 7, 12, 44, 2, 8]
    assert make(8).warm_prefix(ids) == ("miss", len(ids))

    hit = make(8)
    assert hit.warm_prefix(ids) == ("hit", len(ids))
    kinds = {type(c) for c in hit._cache}
    assert cache_utils.QuantizedKVCache in kinds
    assert hit._pld_hybrid is True

    fp16 = make(None)
    status, _ = fp16.warm_prefix(ids)
    assert status == "miss"  # different key: never cross-loads the kv8 file
    assert cache_utils.QuantizedKVCache not in {type(c) for c in fp16._cache}


def test_warm_verify_widths_only_warms_dispatchable_widths(monkeypatch):
    """Warming is for widths templated on S — the ones the fused kernel
    dispatches. Wider verify steps take the dequantize-and-fuse branch, which
    is one stock kernel at any width and has nothing to compile, so warming
    them built variants no step could reach. (Before the cap fix this was the
    tell: chad paid the Metal compile for exactly the widths _eligible refused.)
    """
    from chad import mlx_qsdpa

    seen = {}

    def _fake_warm(widths, hq, hkv, dtype, n=None):
        seen["widths"] = sorted(widths)
        return len(seen["widths"])

    monkeypatch.setenv("CHAD_USE_PLD", "1")

    eng = object.__new__(Engine)
    eng.kv_bits = 8
    eng._dflash = object()
    eng.dflash_adaptive = True
    eng.dflash_num_draft = 7
    eng._n_attn_heads, eng._n_kv_heads = 24, 4       # the shipped gqa-6 shape
    # wide-PLD is the only path that asks for widths past the fused cap.
    eng.prompt_lookup = True
    eng.pld_wide = True
    eng.pld_wide_draft = 31
    eng.pld_wide_min_draft = 8
    eng.model = _StubParams()

    eng._warm_verify_widths(warm=_fake_warm)

    cap = mlx_qsdpa._wide_s_max(6)
    assert seen["widths"], "nothing warmed"
    assert max(seen["widths"]) <= cap
    # every block width the schedule can dispatch (2..8) is warmed
    assert set(range(2, 9)) <= set(seen["widths"])
    # wide-PLD widths under the cap are warmed, the ones above it are not
    assert 10 in seen["widths"] and 24 in seen["widths"]
    assert 32 not in seen["widths"]


class _StubParams:
    """Just enough model surface for _warm_verify_widths to read a dtype."""

    def parameters(self):
        return {"w": mx.zeros((2, 2), dtype=mx.bfloat16)}


def test_reserved_prefill_matches_growing_prefill(tiny):
    """Prefill reserves the quantized caches' final size once instead of letting
    every chunk grow them by concatenation. That changes where the bytes live, not
    what they are: the same chunks leave identical cache contents, offsets and
    next-token logits either way, and the buffers end sized for the whole prompt."""
    from chad import mlx_qsdpa
    mlx_qsdpa.install()
    ids = [int(t) for t in mx.random.randint(0, 200, (700,), key=mx.random.key(3)).tolist()]

    def run(reserve: bool):
        eng = _loaded_engine(tiny, kv_bits=8)
        if not reserve:
            eng._reserve_kv = lambda total: None
        eng._prefill(ids, chunk=128)
        logits = eng.model(mx.array([[ids[-1]]]), cache=eng._cache)
        return eng, logits

    grown, lg = run(False)
    reserved, lr = run(True)
    assert mx.array_equal(lg, lr).item()
    for a, b in zip(grown._cache, reserved._cache):
        if type(a) is not cache_utils.QuantizedKVCache:
            continue
        assert a.offset == b.offset
        for x, y in zip(a.state, b.state):
            for u, v in zip(x, y):
                assert mx.array_equal(u, v).item()
    q = next(c for c in reserved._cache if type(c) is cache_utils.QuantizedKVCache)
    assert q.keys[0].shape[-2] >= len(ids)


class _Flaky:
    """The tiny model, failing its third 128-wide forward like a Metal OOM."""

    def __init__(self, m):
        self.m, self.calls = m, 0

    def make_cache(self):
        return self.m.make_cache()

    def __call__(self, x, cache=None):
        if x.shape[1] == 128:
            self.calls += 1
            if self.calls == 3:
                raise RuntimeError("[METAL] Command buffer execution failed: "
                                   "Insufficient Memory")
        return self.m(x, cache=cache)


def _flaky_engine(tiny, ids):
    """A quantized-cache engine with ids[:40] resident, a model that OOMs on its
    third 128-wide chunk, and a record of every `_reserve_kv` total asked for."""
    eng = _loaded_engine(tiny, kv_bits=8)
    eng._prefill(ids[:40], chunk=128)
    eng._cached_ids = ids[:40]
    eng.model = _Flaky(tiny)
    totals: list[int] = []
    reserve = eng._reserve_kv

    def recording(total):
        totals.append(total)
        return reserve(total)

    eng._reserve_kv = recording
    return eng, totals


def test_prefill_oom_replay_is_interruptible_and_reports_progress(tiny):
    """The replay re-feeds the resident prefix whole (every caller's ledger is "prefix
    plus the count returned"), then this call's own tokens under the caller's
    should_stop: a stop there is a short count for the caller, with the prefix and
    the replayed part in the cache. Progress walks back and climbs again on the
    call's own scale rather than freezing for the duration."""
    from chad import mlx_qsdpa
    mlx_qsdpa.install()
    ids = [int(t) for t in mx.random.randint(0, 200, (600,), key=mx.random.key(5)).tolist()]
    flaky, _ = _flaky_engine(tiny, ids)
    bound = flaky._cache
    # Two 128-chunks pass, the third OOMs; the replay's fed half then runs two
    # 64-chunks before the stop lands.
    answers = iter([False] * 5 + [True] * 8)
    progress: list[tuple[int, int]] = []
    fed = flaky._prefill(ids[40:], should_stop=lambda: next(answers), chunk=128,
                         on_progress=lambda d, n: progress.append((d, n)))
    assert fed == 128 and flaky.model.calls == 3
    assert flaky._cache is bound and flaky._cached_ids == ids[:40]
    qkv = [c for c in flaky._cache if type(c) is cache_utils.QuantizedKVCache]
    assert all(c.offset == 40 + fed for c in qkv)
    assert all(n == 560 for _, n in progress)
    done = [d for d, _ in progress]
    assert done[:2] == [128, 256]                      # the two chunks before the OOM
    replay = done[2:]
    assert replay and replay == sorted(replay) and max(replay) < 256
    # and the cache still works: the fed part is there to build on
    assert flaky._prefill(ids[40 + fed:40 + fed + 8], chunk=8) == 8
    assert all(c.offset == 48 + fed for c in qkv)


def test_prefill_cancelled_before_it_starts_reserves_nothing(tiny):
    """A call entered with should_stop already true must not pay the full-cache copy
    that sizing the quantized buffers for a prompt it will never feed costs."""
    from chad import mlx_qsdpa
    mlx_qsdpa.install()
    ids = list(range(1, 300))
    eng, totals = _flaky_engine(tiny, ids)
    assert eng._prefill(ids[40:], should_stop=lambda: True, chunk=64) == 0
    assert totals == []


def test_prefill_oom_on_a_quantized_cache_rebuilds_it(tiny):
    """A quantized cache takes no per-chunk snapshot (holding its buffers would make
    every chunk copy the whole cache), so a caught Metal OOM rebuilds it instead: the
    prefill still completes, and leaves the same cache — contents, offsets, next-token
    logits and the cached-ids bookkeeping — as a prefill that never failed."""
    from chad import mlx_qsdpa
    mlx_qsdpa.install()
    ids = [int(t) for t in mx.random.randint(0, 200, (600,), key=mx.random.key(5)).tolist()]

    flaky, totals = _flaky_engine(tiny, ids)
    bound = flaky._cache                  # what generate/_generate_spec decode against
    assert flaky._snapshot_cache_refs() is None
    assert flaky._prefill(ids[40:], chunk=128) == len(ids) - 40
    assert flaky.model.calls >= 3 and flaky._cached_ids == ids[:40]
    # Rebuilt inside the list the callers hold, not into a new one.
    assert flaky._cache is bound
    # The rebuilt cache was sized to what it held (the replay's own 296); the rest of
    # the prompt is reserved again afterwards instead of growing chunk by chunk.
    assert 296 in totals and totals[-1] == 600 and totals.index(296) < len(totals) - 1
    flaky.model = tiny

    # The rebuild replays the 40 cached + 256 fed tokens from scratch at the halved
    # chunk and carries on at it; chunking moves a hybrid's rounding, so the clean
    # reference follows the same schedule.
    clean = _loaded_engine(tiny, kv_bits=8)
    clean._prefill(ids[:296], chunk=64)
    clean._prefill(ids[296:], chunk=64)
    probe = mx.array([[ids[-1]]])
    assert mx.array_equal(clean.model(probe, cache=clean._cache),
                          flaky.model(probe, cache=flaky._cache)).item()
    for a, b in zip(clean._cache, flaky._cache):
        if type(a) is cache_utils.QuantizedKVCache:
            assert a.offset == b.offset
