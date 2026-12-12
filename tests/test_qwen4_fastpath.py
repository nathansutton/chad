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


mx = pytest.importorskip("mlx.core")
qwen4_exp = pytest.importorskip("mlx_lm.models.qwen4_exp")

from test_engine_qwen4 import _KV, _engine, _ids, _text_config  # noqa: E402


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
