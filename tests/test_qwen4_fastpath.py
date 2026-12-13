"""gguf_qwen4's compiled one-token decode step against the stock graph, on a tiny
random qwen4_exp (the same toy model test_engine_qwen4 uses), and the n-gram table's
parallel row reader against the memory map."""

import os

import numpy as np
import pytest

from chad import gguf_qwen4


def test_row_reader_reads_the_rows_the_map_holds(tmp_path):
    rng = np.random.default_rng(0)
    table = rng.integers(0, 256, (500, 72), dtype=np.uint8)
    path = tmp_path / "t.bin"
    head = b"x" * 192
    path.write_bytes(head + table.tobytes())
    reader = gguf_qwen4._RowReader(str(path), len(head), 72)
    rows = np.array([0, 499, 7, 7, 250, 3, 498, 1, 2, 3, 4, 5, 6, 8, 9, 10], dtype=np.int64)
    np.testing.assert_array_equal(reader.gather(rows), table[rows])
    with pytest.raises(OSError):
        reader.gather(np.array([500]))
    os.close(reader.fd)


def test_the_shipped_draft_vocabulary_is_a_ranked_list_of_distinct_ids():
    path = os.path.join(os.path.dirname(gguf_qwen4.__file__), gguf_qwen4._DRAFT_VOCAB)
    ids = np.fromfile(path, dtype="<u4")
    assert ids.size == gguf_qwen4.DRAFT_HEAD_ROWS == np.unique(ids).size
    assert int(ids.max()) < 248320          # Qwen4-35B-A3B's output rows


mx = pytest.importorskip("mlx.core")
qwen4_exp = pytest.importorskip("mlx_lm.models.qwen4_exp")

from test_engine_qwen4 import _KV, VOCAB, _engine, _ids, _text_config  # noqa: E402


def _model():
    mx.random.seed(0)
    model = qwen4_exp.Model(qwen4_exp.ModelArgs(model_type="qwen4_moe",
                                                text_config=_text_config()))
    gguf_qwen4.install_mtp(model)
    model.eval()
    mx.eval(model.parameters())
    return model


def _decode(eng, prompt, steps):
    eng._reset_cache()
    eng._prefill(prompt[:-1])
    tok, toks, logits = prompt[-1], [], []
    for _ in range(steps):
        out = eng.model(mx.array([[tok]], dtype=mx.uint32), cache=eng._cache)[0, -1]
        logits.append(np.asarray(out.astype(mx.float32)))
        tok = int(mx.argmax(out).item())
        toks.append(tok)
    return toks, np.stack(logits)


@pytest.mark.parametrize("bits", [None, 8], ids=["fp16", "q8"])
def test_fastpath_decodes_as_the_stock_graph(bits, monkeypatch):
    monkeypatch.delenv("CHAD_NO_FASTPATH", raising=False)
    _KV["bits"], _KV["mtp"] = bits, False
    try:
        stock, fast = _engine(_model()), _engine(_model())
        assert gguf_qwen4.install_fastpath(fast.model)
        assert all(type(layer).__name__.startswith("Fast") for layer in fast.model.model.layers)
        prompt = _ids(48, 3)          # past the indexer budget: sparse reads included
        want, want_logits = _decode(stock, prompt, 24)
        got, got_logits = _decode(fast, prompt, 24)
    finally:
        _KV["bits"], _KV["mtp"] = None, False
    assert got == want
    np.testing.assert_allclose(got_logits, want_logits, rtol=0, atol=2e-3)


def test_fastpath_is_skipped_on_request(monkeypatch):
    monkeypatch.setenv("CHAD_NO_FASTPATH", "1")
    model = _model()
    assert not gguf_qwen4.install_fastpath(model)
    assert not any(type(layer).__name__.startswith("Fast") for layer in model.model.layers)


@pytest.mark.parametrize("right", [[True], [False], [True, True, False, True, False]],
                         ids=["all-accepted", "all-rejected", "partial"])
@pytest.mark.parametrize("bits", [None, 8], ids=["fp16", "q8"])
def test_drafting_on_the_fastpath_emits_stock_serial_tokens(right, bits, monkeypatch):
    """MTP drafting with the compiled bodies at every verify width (and the rollback
    and re-feed that rejected drafts take) emits what stock serial decoding does."""
    from test_engine_qwen4 import BUDGET, _generating_engine, _oracle, _plain_ids

    monkeypatch.delenv("CHAD_NO_FASTPATH", raising=False)
    _KV["bits"], _KV["mtp"] = bits, True
    try:
        prompt = _ids(BUDGET + 5, seed=40)
        truth = _plain_ids(_model(), prompt, 18)
        fast = _model()
        assert gguf_qwen4.install_fastpath(fast)
        eng = _generating_engine(fast, eos=[7])
        _, stats = eng._generate_spec(list(prompt), 18, None, None,
                                      drafter_cls=_oracle(truth, right))
    finally:
        _KV["bits"], _KV["mtp"] = None, False
    assert list(stats.gen_ids) == truth
    assert stats.draft_proposed > 0


# ------------------------------------------------------------- the draft head

def _gguf_head(model):
    """`model` with its output matrix in GGUF blocks (Q8_0), as a real file has it."""
    from gguf import GGMLQuantizationType, quants

    from chad import gguf_pack

    w = np.asarray(model.lm_head.weight.astype(mx.float32))
    raw = quants.quantize(w, GGMLQuantizationType.Q8_0)
    GGUFLinear, _ = gguf_pack._module_classes()
    model.lm_head = GGUFLinear(mx.array(raw), GGMLQuantizationType.Q8_0.value, w.shape[1])
    return model


def _ranked(rows: int) -> np.ndarray:
    return np.random.default_rng(5).permutation(VOCAB)[:rows].astype(np.uint32)


def test_the_draft_head_scores_its_rows_and_learns_a_missing_token():
    model = _gguf_head(_model())
    full = model.lm_head
    ranked = _ranked(40)
    head = gguf_qwen4.DraftHead(full, ranked, rows=40, extra=2)
    assert len(head) == 40
    h = mx.random.normal((1, 1, full.in_dims), key=mx.random.key(1)).astype(mx.bfloat16)
    want = np.asarray(full(h).reshape(-1).astype(mx.float32))

    def scores():
        return np.asarray(head.logits(h).astype(mx.float32))

    np.testing.assert_array_equal(scores()[ranked], want[ranked])
    outside = np.setdiff1d(np.arange(VOCAB), ranked)
    assert np.isneginf(scores()[outside]).all()
    assert int(head.argmax(h)) == int(ranked[np.argmax(want[ranked])])

    # A token of the session the list lacks has its row from the next refresh on.
    missing = int(outside[0])
    head.note([missing, int(ranked[0]), VOCAB + 5])    # one new, one held, one invalid
    assert len(head) == 40
    head.refresh()
    assert len(head) == 41
    assert scores()[missing] == want[missing]
    kept = np.append(ranked, missing)
    assert int(head.argmax(h)) == int(kept[np.argmax(want[kept])])

    # The session's rows are bounded (two here): the oldest goes first.
    head.note([int(outside[1]), int(outside[2])])
    head.refresh()
    assert len(head) == 42
    got = scores()
    assert np.isneginf(got[missing]) and np.isfinite(got[outside[1:3]]).all()
    np.testing.assert_array_equal(got[ranked], want[ranked])


def test_no_draft_head_without_gguf_blocks_or_on_request():
    stock = _model()                        # a float output matrix
    assert gguf_qwen4.draft_head(stock) is None
    model = _gguf_head(_model())
    assert gguf_qwen4.draft_head(model, rows=0) is None
    # The shipped list ranks a 248k vocabulary: it does not fit this one.
    assert gguf_qwen4.draft_head(model) is None


def test_the_compiled_draft_step_is_the_blocks_own(monkeypatch):
    """`draft_step` through the two compiled calls against the stock block and head,
    on caches that read the same prompt, over a chain of drafts."""
    monkeypatch.delenv("CHAD_NO_FASTPATH", raising=False)
    _KV["bits"], _KV["mtp"] = None, True
    try:
        stock, fast = _engine(_model()), _engine(_model())
        assert gguf_qwen4.install_fastpath(fast.model)
        assert type(fast.model.model.mtp.block).__name__.startswith("Fast")
        prompt = _ids(48, 6)
        out = []
        for eng in (stock, fast):
            eng._prefill(prompt, chunk=len(prompt))
            mtp, embed = eng.model.model.mtp, eng.model.model.embed_tokens
            rows, residual = eng._cache[-2], eng._cache[-1][0]
            hidden = []
            for tok in (9, 21, 40):
                residual, h = mtp.draft_step(embed, mx.array([[tok]], dtype=mx.uint32),
                                             residual, rows)
                hidden.append(np.asarray(h.astype(mx.float32)))
            assert [m.offset for m in rows.caches] == [len(prompt) + 3] * 2
            out.append(np.stack(hidden))
    finally:
        _KV["bits"], _KV["mtp"] = None, False
    np.testing.assert_allclose(out[1], out[0], rtol=0, atol=2e-3)


@pytest.mark.parametrize("temp", [0.0, 1.0], ids=["greedy", "sampled"])
def test_drafting_over_a_slice_of_the_vocabulary_keeps_the_output(temp, monkeypatch):
    """The real drafter picking from half the output matrix: greedy output is plain
    decoding's, sampled decoding keeps one cache row per ledger token, and the
    tokens the slice lacked are learned."""
    from test_engine_qwen4 import BUDGET, _generating_engine, _leaves, _plain_ids

    monkeypatch.delenv("CHAD_NO_FASTPATH", raising=False)
    _KV["bits"], _KV["mtp"] = None, True
    try:
        prompt = _ids(BUDGET + 5, seed=41)
        truth = _plain_ids(_gguf_head(_model()), prompt, 24)
        model = _gguf_head(_model())
        assert gguf_qwen4.install_fastpath(model)
        eng = _generating_engine(model, eos=[7])
        eng._draft_head = gguf_qwen4.DraftHead(model.lm_head, _ranked(VOCAB // 2),
                                               rows=VOCAB // 2)
        if temp:
            eng.temp, eng.top_k, eng.top_p = temp, 20, 0.95
        _, stats = eng.generate(list(prompt), max_tokens=24)
        rows = [c.offset for c in eng._attention_leaves()]
        assert rows == [len(eng._cached_ids)] * _leaves(), (rows, len(eng._cached_ids))
    finally:
        _KV["bits"], _KV["mtp"] = None, False
    assert stats.draft_proposed > 0
    if not temp:
        assert list(stats.gen_ids) == truth
        assert len(eng._draft_head) > VOCAB // 2


# ------------------------------------------------------------- rollback without a re-feed

def _recurrent(eng):
    from mlx_lm.models import cache as cache_utils
    return [c for c in eng._cache if isinstance(c, cache_utils.ArraysCache)]


@pytest.mark.parametrize("keep", [1, 2, 4, 5])
@pytest.mark.parametrize("bits", [None, 8], ids=["fp16", "q8"])
def test_a_verify_lands_on_any_prefix_without_reading_it_again(keep, bits, monkeypatch):
    """A five-token forward with the collector armed, landed on its first `keep`
    tokens and trimmed, against a cache that read only those: every recurrent array
    (deltanet windows and states, the PLE layer's windows, the held residual), every
    row count, and the next step's logits."""
    monkeypatch.delenv("CHAD_NO_FASTPATH", raising=False)
    _KV["bits"], _KV["mtp"] = bits, True
    try:
        prompt, step = _ids(48, 7), _ids(5, 8)
        engines = []
        for _ in range(2):
            eng = _engine(_model())
            assert gguf_qwen4.install_fastpath(eng.model)
            eng._prefill(prompt, chunk=len(prompt))
            engines.append(eng)
        wide, narrow = engines

        with gguf_qwen4.rewinding() as rewind:
            wide.model(mx.array([step], dtype=mx.uint32), cache=wide._cache)
        assert rewind.covers(_recurrent(wide))
        rewind.land(keep)
        wide._trim_kv(len(step) - keep)

        narrow.model(mx.array([step[:keep]], dtype=mx.uint32), cache=narrow._cache)
        assert [c.offset for c in wide._attention_leaves()] \
            == [c.offset for c in narrow._attention_leaves()] == [len(prompt) + keep] * 6
        for got, want in zip(_recurrent(wide), _recurrent(narrow), strict=True):
            for a, b in zip(got.cache, want.cache, strict=True):
                assert a.shape == b.shape and a.dtype == b.dtype
                np.testing.assert_allclose(np.asarray(a.astype(mx.float32)),
                                           np.asarray(b.astype(mx.float32)),
                                           rtol=0, atol=2e-3)
        nxt = mx.array([[11]], dtype=mx.uint32)
        got = np.asarray(wide.model(nxt, cache=wide._cache)[0, -1].astype(mx.float32))
        want = np.asarray(narrow.model(nxt, cache=narrow._cache)[0, -1].astype(mx.float32))
    finally:
        _KV["bits"], _KV["mtp"] = None, False
    np.testing.assert_allclose(got, want, rtol=0, atol=2e-3)


def test_a_forward_on_the_stock_graph_is_not_covered():
    """Without the compiled layers nothing records: the engine must re-feed."""
    _KV["bits"], _KV["mtp"] = None, True
    try:
        eng = _engine(_model())
        eng._prefill(_ids(48, 7), chunk=48)
        with gguf_qwen4.rewinding() as rewind:
            eng.model(mx.array([_ids(3, 8)], dtype=mx.uint32), cache=eng._cache)
        assert not rewind.covers(_recurrent(eng))
    finally:
        _KV["bits"], _KV["mtp"] = None, False
