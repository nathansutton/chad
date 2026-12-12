"""GGUF block dequantizers: the Metal ``deq32_*`` functions against gguf.quants' numpy
decoders, bit for bit, on real blocks of every format the shipped GGUF uses.

``fixtures/gguf_blocks.npz`` maps each ggml type name to a uint8 ``[3, row_bytes]``
array: rows 0, R/2 and R-1 of the first tensor of that type in
Qwen3.8-27B-UD-IQ3_XXS.gguf, each cut to 4 blocks from the start of the row followed
by 4 from its middle (16 + 16 for the 32-value blocks of Q8_0 and IQ4_NL). IQ4_NL is
the one format that file does not use; its rows come from Qwen3.8-27B-UD-Q3_K_XL.gguf.
Re-extract with::

    r = gguf.GGUFReader(path)
    t = next(t for t in r.tensors if int(t.tensor_type) == q and t.data.ndim == 2)
    bb = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType(q)][1]
    nb, mid = (32 if q in (8, 20) else 8), t.data.shape[1] // bb // 2
    rows = [0, t.data.shape[0] // 2, t.data.shape[0] - 1]
    blk = np.concatenate([t.data[rows, :nb // 2 * bb],
                          t.data[rows, mid * bb:(mid + nb // 2) * bb]], axis=1)
"""

import os

import numpy as np
import pytest
from gguf import GGML_QUANT_SIZES, GGMLQuantizationType, quants

from chad import mlx_gguf

_FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures",
                        "gguf_blocks.npz")


def _blocks() -> dict[str, np.ndarray]:
    with np.load(_FIXTURE) as z:
        return {name: z[name] for name in z.files}


def test_registry_matches_gguf():
    for qtype, fmt in mlx_gguf.FORMATS.items():
        gt = GGMLQuantizationType(qtype)
        assert gt.name == fmt.name
        assert GGML_QUANT_SIZES[gt] == (fmt.block_values, fmt.block_bytes)


def test_fixture_covers_every_format():
    assert {GGMLQuantizationType[n].value for n in _blocks()} == set(mlx_gguf.FORMATS)


@pytest.mark.parametrize("name", sorted(f.name for f in mlx_gguf.FORMATS.values()))
def test_metal_matches_numpy_bit_exact(name):
    mx = pytest.importorskip("mlx.core")
    raw = _blocks()[name]
    qtype = GGMLQuantizationType[name].value
    k = raw.shape[1] // mlx_gguf.FORMATS[qtype].block_bytes * mlx_gguf.FORMATS[qtype].block_values
    ref = quants.dequantize(raw, GGMLQuantizationType(qtype))
    assert ref.shape == (raw.shape[0], k) and ref.dtype == np.float32
    w = mx.array(raw)
    got32 = mlx_gguf.dequantize(w, qtype, k, mx.float32)
    got16 = mlx_gguf.dequantize(w, qtype, k, mx.bfloat16)
    mx.eval(got32, got16)
    got = np.array(got32)
    bad = np.flatnonzero(got != ref)
    assert bad.size == 0, (name, bad[:8], got.ravel()[bad[:8]], ref.ravel()[bad[:8]])
    assert mx.array_equal(got16, mx.array(ref).astype(mx.bfloat16)).item()


def test_rejects_wrong_row_bytes():
    mx = pytest.importorskip("mlx.core")
    with pytest.raises(ValueError):
        mlx_gguf.dequantize(mx.zeros((2, 100), dtype=mx.uint8), 12, 256, mx.float32)


@pytest.mark.parametrize("name", sorted(f.name for f in mlx_gguf.FORMATS.values()))
@pytest.mark.parametrize("m", [1, 2, 8, 11, 16, 17, 32, 33, 128, 129])
@pytest.mark.parametrize("n", [3, 37])
def test_matmul_matches_the_dequantized_product(name, m, n):
    """Every width route — the register kernel (1, 2), the MMA kernel (3..32, one to
    four column tiles, padded rows), the MMA kernel in slices (33..128) and
    dequantize-then-matmul (129) — against
    x @ W.T on the exact float32 weights, at a row count that fills no tile evenly.
    The MMA route multiplies in fp16, so the tolerance is fp16's, not bf16's."""
    mx = pytest.importorskip("mlx.core")
    raw = np.resize(_blocks()[name], (n, _blocks()[name].shape[1]))
    qtype = GGMLQuantizationType[name].value
    fmt = mlx_gguf.FORMATS[qtype]
    k = raw.shape[1] // fmt.block_bytes * fmt.block_values
    w = mx.array(raw)
    x = mx.random.normal((m, k), key=mx.random.key(m)).astype(mx.bfloat16)
    ref = x.astype(mx.float32) @ mx.array(quants.dequantize(raw, GGMLQuantizationType(qtype))).T
    got = mlx_gguf.matmul(x, w, qtype, k).astype(mx.float32)
    err = float(mx.abs(got - ref).max()) / float(mx.abs(ref).max())
    assert got.shape == (m, raw.shape[0]) and err < 1e-2, (name, m, err)


def test_verify_kernel_saturates_instead_of_overflowing_fp16():
    """An activation past fp16's range must not turn the verify widths' output into
    inf: in a verify forward that would reach the KV cache and recurrent state."""
    mx = pytest.importorskip("mlx.core")
    raw = _blocks()["Q4_K"]
    k = raw.shape[1] // 144 * 256
    x = mx.random.normal((4, k), key=mx.random.key(0)).astype(mx.bfloat16)
    x = mx.where(mx.arange(k) == 5, mx.array(1.0e5, dtype=mx.bfloat16), x)
    got = mlx_gguf.matmul(x, mx.array(raw), 12, k)
    assert bool(mx.all(mx.isfinite(got)).item())


def _short_rows(name: str, values: int, n: int) -> tuple[np.ndarray, int, int]:
    """`n` rows of the format's fixture blocks cut to `values` values each."""
    qtype = GGMLQuantizationType[name].value
    fmt = mlx_gguf.FORMATS[qtype]
    keep = values // fmt.block_values * fmt.block_bytes
    raw = np.ascontiguousarray(np.resize(_blocks()[name], (n, _blocks()[name].shape[1]))[:, :keep])
    return raw, qtype, values


@pytest.mark.parametrize("name", sorted(f.name for f in mlx_gguf.FORMATS.values()))
@pytest.mark.parametrize("values", [256, 512])
@pytest.mark.parametrize("m", [1, 2])
def test_short_rows_split_lanes_and_match(name, values, m):
    """Rows of fewer than 32 chunks share a simdgroup between rows (8 or 16 lanes a
    row); the sums must still be x @ W.T, for a row count no slot fills evenly."""
    mx = pytest.importorskip("mlx.core")
    assert mlx_gguf._lanes_per_row(values) == values // 32
    raw, qtype, k = _short_rows(name, values, 37)
    x = mx.random.normal((m, k), key=mx.random.key(values + m)).astype(mx.bfloat16)
    ref = x.astype(mx.float32) @ mx.array(quants.dequantize(raw, GGMLQuantizationType(qtype))).T
    got = mlx_gguf.matmul(x, mx.array(raw), qtype, k).astype(mx.float32)
    err = float(mx.abs(got - ref).max()) / float(mx.abs(ref).max())
    assert got.shape == (m, 37) and err < 1e-2, (name, values, m, err)


@pytest.mark.parametrize("name", sorted(f.name for f in mlx_gguf.FORMATS.values()))
@pytest.mark.parametrize("values", [256, 1024])
@pytest.mark.parametrize("picks", [1, 8, 33])
def test_gather_matvec_reads_each_picks_expert(name, values, picks):
    """Pick p is x[p] times expert idx[p]'s rows, read in place from the stack;
    repeated and out-of-order experts included. One pick at a long row is the plain
    matvec, bit for bit."""
    mx = pytest.importorskip("mlx.core")
    n_exp, n = 5, 19
    raw, qtype, k = _short_rows(name, values, n_exp * n)
    stack = mx.array(raw.reshape(n_exp, n, -1))
    rng = np.random.default_rng(picks)
    idx = rng.integers(0, n_exp, picks).astype(np.uint32)
    x = mx.random.normal((picks, k), key=mx.random.key(picks)).astype(mx.bfloat16)
    dense = quants.dequantize(raw, GGMLQuantizationType(qtype)).reshape(n_exp, n, k)
    ref = mx.concatenate([x[p:p + 1].astype(mx.float32) @ mx.array(dense[e]).T
                          for p, e in enumerate(idx.tolist())])
    got = mlx_gguf.gather_matvec(x, stack, mx.array(idx), qtype, k).astype(mx.float32)
    err = float(mx.abs(got - ref).max()) / float(mx.abs(ref).max())
    assert got.shape == (picks, n) and err < 1e-2, (name, values, picks, err)
    if picks == 1 and mlx_gguf._on_metal():
        plain = mlx_gguf.matmul(x, stack[int(idx[0])], qtype, k)
        assert bool(mx.array_equal(mlx_gguf.gather_matvec(x, stack, mx.array(idx), qtype, k),
                                   plain))
