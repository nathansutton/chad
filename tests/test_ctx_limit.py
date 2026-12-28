"""The context governor on a stack where the fused attention patch cannot
install. mlx-lm 0.32.3 moved every model into its own package and
`scaled_dot_product_attention` out of `mlx_lm.models.base` with them; both
entry points used to raise `AttributeError` on the missing attribute. The
shipped Qwen4 swallowed that into the silent fixed 120k cap on every Mac
(#172), and any other `--model` crashed `Engine.load()`. These pin the three
seams that keep the limit RAM-aware either way — `installed()`/`install()`
declining, the engine answering its own prefill allowance, and
`_compute_ctx_limit` reaching the formula — with the mlx probes stubbed at
the module boundary: no weights, no Metal, runs anywhere."""

import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from chad import cli, mlx_qsdpa  # noqa: E402
from chad.engine import Engine  # noqa: E402

# The shipped model's measured governor inputs (#172): 15.18 GB resident on a
# 24 GB box, 17,600 B/token of 8-bit KV, a 1M window.
ACTIVE = 15.18e9
KV_BPT = 17_600.0
WINDOW = 1_048_576
# Budgets at which the two floors yield 80k and 40k tokens on that box — the
# issue's own scenario, before the live host band.
FLAT_BUDGET = (ACTIVE + cli.PREFILL_TRANSIENT_BYTES + 80_000 * KV_BPT) / 0.975
TALL_BUDGET = (ACTIVE + cli.PREFILL_TRANSIENT_BYTES_UNSLICED + 40_000 * KV_BPT) / 0.975
FALLBACK = 120_000   # the old fixed cap the issue found every Mac stuck at


def _bare_engine(qwen4: bool) -> Engine:
    """The governor's inputs and nothing else: it reads `effective_ctx`,
    `kv_bits`, `resident_tokens` and `kv_bytes_per_token` off the engine."""
    eng = object.__new__(Engine)
    eng._qwen4 = qwen4
    eng.effective_ctx = WINDOW
    eng.kv_bits = 8
    eng._cached_ids = []
    eng.kv_bytes_per_token = KV_BPT
    return eng


def _stub_mlx(monkeypatch, budget: float) -> None:
    """`mlx.core`'s two governor probes, so the formula runs off-Metal."""
    core = types.ModuleType("mlx.core")
    core.get_active_memory = lambda: ACTIVE
    core.device_info = lambda: {"max_recommended_working_set_size": budget}
    parent = types.ModuleType("mlx")
    parent.core = core
    monkeypatch.setitem(sys.modules, "mlx", parent)
    monkeypatch.setitem(sys.modules, "mlx.core", core)


def _stub_mlx_lm_without_seam(monkeypatch) -> None:
    """`mlx_lm.models.base` as 0.32.3+ carries it: the module is there, the
    attention helper is not. The cache module comes along so a regression past
    the missing-attribute check fails loudly instead of on an ImportError."""
    base = types.ModuleType("mlx_lm.models.base")
    cache = types.ModuleType("mlx_lm.models.cache")
    cache.QuantizedKVCache = type("QuantizedKVCache", (), {})
    models = types.ModuleType("mlx_lm.models")
    models.base = base
    models.cache = cache
    lm = types.ModuleType("mlx_lm")
    lm.models = models
    for name, mod in (("mlx_lm", lm), ("mlx_lm.models", models),
                      ("mlx_lm.models.base", base), ("mlx_lm.models.cache", cache)):
        monkeypatch.setitem(sys.modules, name, mod)


def _governor_env(monkeypatch, budget: float) -> None:
    _stub_mlx(monkeypatch, budget)
    _stub_mlx_lm_without_seam(monkeypatch)
    # vm_stat is unfindable on an empty PATH, so the host band reads None on
    # every platform and the limit is the pure Metal formula.
    monkeypatch.setenv("PATH", "")
    for var in ("CHAD_CTX_LIMIT", "CHAD_CTX_SAFETY", "CHAD_CTX_SLOPE_FACTOR",
                "CHAD_NO_PREFILL_SLICE", "CHAD_NO_QSDPA"):
        monkeypatch.delenv(var, raising=False)


def test_missing_seam_declines_instead_of_raising(monkeypatch):
    """#172's crash half: `install()` runs on every non-Qwen4 load and
    `installed()` on every governor read through `prefill_sliced()`; on the
    seam-less mlx-lm both must answer False, not raise. The stubbed kernel check
    stands in for the real one so a regression reaches the attribute access and
    fails here instead of skipping to an ImportError."""
    _stub_mlx(monkeypatch, 0.0)
    _stub_mlx_lm_without_seam(monkeypatch)
    monkeypatch.delenv("CHAD_NO_QSDPA", raising=False)
    assert mlx_qsdpa.installed() is False
    assert mlx_qsdpa.prefill_sliced() is False
    assert mlx_qsdpa.install(kernel_ok=lambda: True) is False


def test_qwen4_allowance_does_not_ride_on_the_patch(monkeypatch):
    """Qwen4's load() returns before install() ever runs, so on this stack the
    patch is not in — yet Qwen4's prefill never materializes a score slab (its
    attention dequantizes the layer and runs fused SDPA), and charging it the
    27B's unsliced floor drops a 24 GB Mac to the 8,192 minimum. The allowance
    follows the engine's own graph; the stock path still defers to the patch,
    which is not in, so it reports unsliced."""
    _stub_mlx_lm_without_seam(monkeypatch)
    assert _bare_engine(qwen4=True).prefill_sliced() is True
    assert _bare_engine(qwen4=False).prefill_sliced() is False


def test_stock_engine_slices_when_the_patch_is_in(monkeypatch):
    """The other half of the seam: with the helper present AND chad's patch the
    helper, the stock graph's allowance is the flat one."""
    fn = lambda *a, **kw: None  # noqa: E731 — a stand-in helper, never called
    base = types.ModuleType("mlx_lm.models.base")
    base.scaled_dot_product_attention = fn
    models = types.ModuleType("mlx_lm.models")
    models.base = base
    lm = types.ModuleType("mlx_lm")
    lm.models = models
    for name, mod in (("mlx_lm", lm), ("mlx_lm.models", models),
                      ("mlx_lm.models.base", base)):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delenv("CHAD_NO_PREFILL_SLICE", raising=False)
    prev = mlx_qsdpa._patched_sdpa
    mlx_qsdpa._patched_sdpa = fn
    try:
        assert mlx_qsdpa.installed() is True
        assert _bare_engine(qwen4=False).prefill_sliced() is True
    finally:
        mlx_qsdpa._patched_sdpa = prev


def test_qwen4_limit_is_ram_aware_not_the_fixed_cap(monkeypatch):
    """#172's silent half: the governor's transient read raised on the seam-less
    mlx-lm, the broad except swallowed it, and every Mac compacted at the old
    fixed 120k cap with no GOVERNOR line. With the probes stubbed, the shipped
    shape must land on the formula's own number — the flat floor, Qwen4's prefill
    slab-free — never the fallback."""
    _governor_env(monkeypatch, FLAT_BUDGET)
    limit = cli._compute_ctx_limit(_bare_engine(qwen4=True))
    expected = int((FLAT_BUDGET * 0.975 - ACTIVE
                    - cli.PREFILL_TRANSIENT_BYTES) / KV_BPT)
    assert limit == expected
    assert limit < FALLBACK, limit


def test_stock_model_limit_follows_the_patch_state(monkeypatch):
    """A non-Qwen4 model on the seam-less mlx-lm: the patch cannot install, the
    cache stays fp16 (`_resolve_kv_bits` lands on 0), and the tall floor is the
    honest charge — but the limit is still the formula's, not the 120k fallback.
    Were the governor to charge Qwen4's flat floor here, or fall back, the
    mismatch would show."""
    _governor_env(monkeypatch, TALL_BUDGET)
    eng = _bare_engine(qwen4=False)
    eng.kv_bits = 0
    limit = cli._compute_ctx_limit(eng)
    expected = int((TALL_BUDGET * 0.975 - ACTIVE
                    - cli.PREFILL_TRANSIENT_BYTES_UNSLICED) / KV_BPT)
    assert limit == expected
    assert limit < FALLBACK, limit
