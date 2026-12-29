#!/usr/bin/env python3
"""chad — a local, MLX-backed, Claude-Code-style coding agent.

One model (Qwen4-35B-A3B), one entrypoint, run with uv:

    uv run chad                                # interactive full-screen TUI
    uv run chad "fix the bug in greet.py"      # one-shot, headless
    uv run chad -c                             # resume this directory's conversation
    uv run chad --model <repo|dir>             # run different weights

Plus two subcommands, each with its own `--help`: `chad prove`, `chad levers`.

Rare long-session knobs live in env vars — see docs/configuration.md.
"""
import argparse
import json
import os
import platform
import re
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from types import FrameType
from typing import TYPE_CHECKING, Callable, Optional, TypeVar

from . import config, gguf_pack, gguf_qwen4, guardrails, levers
from .base_engine import BackendError
from .diag import log

if TYPE_CHECKING:
    from .agent import Agent
    from .engine import Engine

# Package dir is src/chad/; the project root (two levels up) is the dev clone. If a
# locally-built weights tree exists at <root>/models/ it's preferred (see _pick_model);
# otherwise — the normal case — the default model ships from Hugging Face and downloads
# into the shared HF cache on first use. Point CHAD_MODEL at any local dir to override.
_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_HERE))

# The shipped model: Unsloth's UD-IQ2_M GGUF of Qwen4-35B-A3B, read from their repo as
# it is. Qwen4-35B-A3B is mlx-lm's `qwen4_exp`: 40 layers (30 GatedDeltaNet + 10 sparse
# attention), a 256-expert MoE that runs 8 experts and a shared one per token, hyper-
# connections, and an n-gram table. Unsloth's quants are i-quants and K-quants fitted
# against an importance matrix, which MLX's affine container cannot hold, so chad decodes
# the GGUF blocks natively (gguf_qwen4.py, mlx_gguf.py). The file is two splits: the
# model (15.1 GB, resident) and the n-gram table (11.5 GB, memory-mapped from disk, a
# few rows read per token). The tokenizer is Qwen's own `tokenizer-compat` (13 MB).
# The lighter quants (UD-IQ2_S 14.0, UD-IQ2_XS 13.0, UD-IQ2_XXS 11.9 GB) are one
# `--model` away: `gguf_qwen4.hub_file("UD-IQ2_XXS")` is the spelling.
_HF_MODEL = gguf_qwen4.hub_file()
# A dev clone that already has both splits locally should use them rather than
# re-download — prefer this path when present.
_LOCAL_MODEL = os.path.join(_PROJECT_ROOT, "models", os.path.basename(_HF_MODEL))
# chad targets 24 GB Apple Silicon and nothing smaller. Below this the model still
# loads, but the context governor has little left to spend after ~15.1 GB of weights
# and the prefill transient, so the window shrinks toward its floor. We warn and
# proceed rather than refuse: the harness advises, the caller decides.
_MIN_RAM_GB = 23.5


# These are the STRICT siblings of config.env_int/env_float: a non-numeric value raises
# (int()/float() propagate) rather than warning-and-defaulting. test_cli.py pins that
# contract, and a garbled CHAD_MAX_CONTEXT/CHAD_KV_BITS should fail loud at startup rather
# than silently reverting to the model default. Kept inline here on purpose; the lenient
# config helpers back the mid-run budget knobs in agent.py instead.
def _env_int(name):
    val = os.environ.get(name)
    return int(val) if val else None


def _env_float(name):
    val = os.environ.get(name)
    return float(val) if val else None


# The knobs that size memory. A value that does not parse must stop the run before any
# weights load: read lazily, the same typo is either a traceback or — inside the
# governor's probe guard — a silent fall back to a window the box cannot hold.
_STRICT_INTS = ("CHAD_MAX_CONTEXT", "CHAD_KV_BITS", "CHAD_KV_CACHE_MAX_GB",
                "CHAD_CTX_LIMIT", "CHAD_MTP_DRAFT")
_STRICT_FLOATS = ("CHAD_CTX_SAFETY", "CHAD_CTX_SLOPE_FACTOR")


def _check_numeric_env() -> None:
    """Exit with problem / cause / fix if a memory-sizing knob is set to a non-number."""
    for names, parse, kind in ((_STRICT_INTS, _env_int, "a whole number"),
                               (_STRICT_FLOATS, _env_float, "a number")):
        for name in names:
            try:
                parse(name)
            except ValueError:
                sys.stderr.write(
                    f"chad: {name} is not {kind}\n"
                    f"  cause: {name}={os.environ.get(name)!r}\n"
                    f"  fix:   unset it, or set it to {kind} "
                    f"(for example {name}={'131072' if parse is _env_int else '0.9'}).\n")
                sys.exit(1)


# Qwen3.8's two published sampling recipes. The model card gives DIFFERENT settings
# per mode, and the difference is not cosmetic: non-thinking mode has no reasoning
# block to absorb a loop, so the card calls for a presence penalty ("adjust
# presence_penalty between 0 and 2 to reduce endless repetition") and a tighter
# nucleus. Running --no-think while silently inheriting the thinking recipe is the
# configuration the card warns produces endless repetition — and degenerate
# repetition is already this stack's known failure mode, so the preset is applied
# rather than left to the operator to remember.
#
# Explicit CHAD_* env always wins over the preset (see apply_sampler_env).
THINKING_SAMPLER = {"temp": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                    "presence_penalty": 0.0}
# presence_penalty stays 0.0 despite the card suggesting up to 1.5 for this mode.
# The card's range is written for chat; CODE is inherently repetitive — identifiers,
# keywords and punctuation must be reused — so a flat penalty on every already-emitted
# token pushes the model off valid syntax. Measured on the ky task at 1.5: 45 steps of
# pure exploration, zero edits, and visibly corrupted tool arguments
# (`Search 'KyOptions|interface KyOptions!!'`). Treat it as a tunable to probe, not a
# default to ship: CHAD_PRESENCE_PENALTY still sets it.
NONTHINKING_SAMPLER = {"temp": 0.7, "top_p": 0.80, "top_k": 20, "min_p": 0.0,
                       "presence_penalty": 0.0}


def apply_sampler_preset(eng, thinking: bool):
    """Apply the model-card sampling recipe for the active reasoning mode.

    Call BEFORE apply_sampler_env so an explicit CHAD_* override still wins."""
    preset = THINKING_SAMPLER if thinking else NONTHINKING_SAMPLER
    eng.temp = preset["temp"]
    eng.top_p = preset["top_p"]
    eng.top_k = preset["top_k"]
    eng.min_p = preset["min_p"]
    eng.presence_penalty = preset["presence_penalty"]


_Knob = TypeVar("_Knob", int, float)


def _sampler_knob(var: str, parse: Callable[[str], _Knob]) -> Optional[_Knob]:
    """`parse` applied to env var `var`; None when it is unset, or when it is not a number
    (said once on stderr, and the engine keeps whatever it had)."""
    raw = config.env_str(var)
    if not raw:
        return None
    try:
        return parse(raw)
    except ValueError:
        sys.stderr.write(f"[ignoring {var}={raw!r}: not a number]\n")
        return None


def _whole_number(raw: str) -> int:
    # top_k indexes a vocab axis and is passed to mx.topk — it must stay an int, where
    # every other sampler knob is a float. Coercing it to float would make CHAD_TOP_K=20 a
    # TypeError deep in the sampler; "20.0" is still accepted.
    return int(float(raw))


# The sampler knobs travel TOGETHER, as one call, deliberately.
#
# They used to be sibling blocks inlined in `main()`, which meant every path that builds
# its own engine had to remember to copy all of them — and one didn't copy any, so it ran
# without CHAD_MIN_P and nothing said so. The failure shape is that sibling settings drift
# ONE AT A TIME: a later fix honors the field it touched, looks complete, and leaves its
# neighbours silently dead. There is one function now, so a caller cannot honor `temp`
# and forget `min_p`.
def apply_sampler_env(eng):
    """Apply the sampler-knob environment overrides to `eng`, in place.

    CHAD_TEMP: sampling temperature, all backends. The mode preset sets it (1.0
    thinking, 0.7 non-thinking); 0 is greedy, which is reproducible but has a failure
    mode measured in the field: a stall/garbled call replays itself byte-identically
    on every retry and across "independent" bench reps. Benchmarks and unattended runs
    should set e.g. CHAD_TEMP=0.7 (what the field harnesses run) so retries can take a
    different path.

    CHAD_MIN_P / CHAD_TOP_P / CHAD_TOP_K: quant-tail anti-confabulation knobs, set by
    the mode preset (min-p off) — trim the sub-noise-floor logit tail without touching temp.

    CHAD_PRESENCE_PENALTY: flat score penalty on already-generated tokens; the
    model card's anti-repetition knob for non-thinking mode (useful range 0-2).

    Applied AFTER any mode preset, so an explicit env var always wins."""
    temp = _sampler_knob("CHAD_TEMP", float)
    if temp is not None:
        eng.temp = temp
    min_p = _sampler_knob("CHAD_MIN_P", float)
    if min_p is not None:
        eng.min_p = min_p
    top_p = _sampler_knob("CHAD_TOP_P", float)
    if top_p is not None:
        eng.top_p = top_p
    top_k = _sampler_knob("CHAD_TOP_K", _whole_number)
    if top_k is not None:
        eng.top_k = top_k
    presence_penalty = _sampler_knob("CHAD_PRESENCE_PENALTY", float)
    if presence_penalty is not None:
        eng.presence_penalty = presence_penalty


def _direct_url_json():
    """This install's `direct_url.json` dist-info record (PEP 610), or "" without one."""
    from importlib.metadata import distribution
    return distribution("chad").read_text("direct_url.json") or ""


def _version_string(direct_url_json=_direct_url_json):
    """chad <version> (<vcs commit>) — commit resolves for git installs via
    dist-info/direct_url.json, or from the dev clone's .git; absent otherwise."""
    from . import __version__
    detail = ""
    try:
        import json
        raw = direct_url_json()
        commit = json.loads(raw).get("vcs_info", {}).get("commit_id", "") if raw else ""
        if not commit and os.path.isdir(os.path.join(_PROJECT_ROOT, ".git")):
            commit = subprocess.check_output(
                ["git", "-C", _PROJECT_ROOT, "rev-parse", "--short", "HEAD"],
                text=True, stderr=subprocess.DEVNULL).strip()
        if commit:
            detail = f" ({commit[:12]})"
    except Exception:  # noqa: BLE001 — version detail is best-effort, never fatal
        pass
    return f"chad {__version__}{detail}"


def _host_avail_bytes():
    """Host-wide reclaimable memory (free + inactive pages) via vm_stat, or None.
    The Metal `max_recommended_working_set_size` is a static per-GPU number that
    cannot see what Docker/harbor/browsers are holding; on a 24 GB box running the
    benchmark stack beside the model, PHYSICAL pressure is what jetsam kills on, so
    the context budget must respect it too."""
    try:
        out = subprocess.check_output(["vm_stat"], text=True)
        page = 16384
        m = re.search(r"page size of (\d+)", out)
        if m:
            page = int(m.group(1))
        pages = 0
        for key in ("Pages free", "Pages inactive", "Pages speculative"):
            m = re.search(rf"{key}:\s+(\d+)", out)
            if m:
                pages += int(m.group(1))
        return pages * page if pages else None
    except Exception:  # noqa: BLE001 — a pressure probe must never be the crash
        return None


# Prefill/decode scratch that is live at the same moment the KV cache is. Two floors,
# because two load-time decisions set it. On a quantized cache no OOM-rollback snapshot
# holds the pre-chunk buffers (`Engine._snapshot_cache_refs`), so chunks write in place
# instead of copying the whole cache, and prefill attention runs without the unfused
# path's score slab (`Engine.prefill_sliced`: row slices through `mlx_qsdpa` on the
# 27B, fused SDPA over the dequantized layer on Qwen4): with both, the transient
# is near flat, and the floor covers it. Qwen4 (UD-IQ2_M, 8-bit KV, the first 8 layers,
# no MTP, the 256-token chunk `_adaptive_chunk` falls to near the limit): 1.51 / 1.83 /
# 1.57 / 1.71 / 1.51 / 2.19 GB at 8k / 80k / 131k / 262k / 393k / 508k; more layers add
# nothing past the second attention layer, and `safety` holds the excess at 508k. A 1024
# chunk takes 2.5 at 80k, which only a box with that much free is given. The 27B
# (IQ3_XXS GGUF, 8-bit KV, drafter resident, one load): 1.44 / 1.81 / 1.47 / 1.81 /
# 1.55 / 1.82 / 1.90 GB at 8k / 16k / 24k / 32k / 40k / 48k / 64k. Without either — an
# fp16 cache (CHAD_KV_BITS=0, a shape the fused kernel does not cover), the patch absent
# or CHAD_NO_PREFILL_SLICE — it climbs with context and saturates: 1.82 GB at 8k, 3.19
# at 32k, 4.15 at 49k and 65k (27B, q3, 8-bit KV, snapshot on). Floors only:
# `_compute_ctx_limit` prefers the live `peak - active` once a real prefill has been
# through.
PREFILL_TRANSIENT_BYTES = 2.0e9
PREFILL_TRANSIENT_BYTES_UNSLICED = 4.3e9


def prefill_transient_bytes(kv_bits, sliced):
    """The transient floor a session gets: the flat one only when the cache is
    quantized (`kv_bits`) AND prefill attention runs in slices (`sliced`); each alone
    still leaves one of the two growing terms in place."""
    return PREFILL_TRANSIENT_BYTES if kv_bits and sliced else PREFILL_TRANSIENT_BYTES_UNSLICED


def ram_aware_ctx_limit(eff_ctx, budget_bytes, active_bytes, kv_bytes_per_token,
                        safety=0.975, gen_margin=2048, floor=8192,
                        host_avail_bytes=None, slope_factor=1.0,
                        transient_bytes=PREFILL_TRANSIENT_BYTES):
    """Largest prompt-token budget (= the compaction trigger) that keeps the
    growing KV cache inside a safe slice of the Metal *recommended working set*, given the
    model's already-resident footprint and the *measured* per-token KV cost. Pure +
    measured — replaces the magic `CTX_CAP = 120_000`, an OOM guard set blind to both the
    real per-token cost and the real fixed cost, and so wrong in both directions depending
    on the model.

    `safety` is the ONLY headroom knob, and it holds back 2.5 %. It replaces a pair —
    `safety=0.90` alongside a flat `reserve_gb=1.5` — that guarded one wall with two
    numbers, neither derived from anything measured on the model being run. The rule now
    is that a knob is the wrong home for anything measurable: what the percentage does not
    cover is the prefill transient, and that gets *measured* and subtracted below rather
    than tuned.

    So: `budget*safety`, minus the resident model+SSM floor (`active_bytes`) and the
    prefill transient live alongside the cache (`transient_bytes`), is the bytes free for
    KV; divide by `kv_bytes_per_token` for the token ceiling. Capped at
    `eff_ctx − gen_margin` (the model's real window) and floored so a tight box still gets
    a usable window. Self-calibrates per machine (16 GB → small, 64 GB → near the window).
    Returns None if inputs are unusable so the caller can keep the old fixed cap.

    `slope_factor` multiplies the per-token cost and now defaults to 1.0, because the
    measurement says a token's marginal cost is its KV cost and nothing more. It was 1.75,
    which was the old way of paying for the transient: smear a fixed multi-gigabyte term
    across the per-token divisor and it comes out roughly right at ONE context length on
    ONE box, and wrong everywhere else — over-charging long windows, under-charging short
    ones. The term is fixed, so it is subtracted like one. Kept as a knob for A/B only."""
    if not (budget_bytes and kv_bytes_per_token and active_bytes):
        return None
    usable = budget_bytes * safety - active_bytes - (transient_bytes or 0)
    # The Metal budget is blind to other processes' physical pressure (Docker VM,
    # harbor, browsers). When the host's reclaimable band is tighter than the Metal
    # band, IT is the binding constraint — the KV cache grows into physical pages
    # 1:1, and jetsam kills on physical pressure, not on Metal accounting.
    if host_avail_bytes:
        # NOT symmetric with the Metal branch, on purpose: the transient is not charged
        # here. Metal is a hard allocator wall — the scratch either fits or the allocation
        # fails — whereas the host band is a soft pressure signal the OS can compress and
        # evict around for a spike that lives for one prefill chunk. What it cannot absorb
        # is the KV cache, which stays resident for the session, so that is what this
        # branch sizes. Charging the transient here instead turns a guard meant to bite
        # only under real pressure into the primary constraint: measured right after a
        # 12.3 GB load the reclaimable band reads 3.9 GB (down from 11.4 — the weights
        # just took it, and nothing has been reclaimed yet), and subtracting the
        # transient from that would halve the window with the 2 GB floor and land on
        # the 8192 floor with the 4.3 GB one, on a box with room to spare. Uncharged,
        # that same stale reading may still trim the Metal window by a tenth right
        # after load; the next live recheck reads the band again once the OS has
        # reclaimed, and the window opens back up.
        usable = min(usable, host_avail_bytes * safety)
    if usable <= 0:
        return floor
    ram_ctx = int(usable / (kv_bytes_per_token * slope_factor))
    return max(floor, min(eff_ctx - gen_margin, ram_ctx))


def _compute_ctx_limit(eng):
    """The auto-compaction threshold for a loaded engine. On this non-trimmable hybrid
    cache, compaction forces a full body re-prefill (~79 % of all prefill), so
    we compact as rarely as RAM safely allows: size the trigger from the live Metal
    budget + the model's *measured* per-token KV cost instead of a blind 120 k
    cap that over-compacts. CHAD_CTX_LIMIT still wins (used by tests); CHAD_CTX_SAFETY is
    the single headroom knob (default 0.975 — hold back 2.5 % of the Metal budget). Falls
    back to the old fixed cap if the memory APIs or the KV measurement are unavailable.
    Needs eng.load() to have run (reads effective_ctx + kv_bytes_per_token)."""
    ctx_limit = _env_int("CHAD_CTX_LIMIT")
    if not ctx_limit:
        try:
            import mlx.core as mx
            # Subtract the resident KV from active so a LIVE recheck (mid-session,
            # cache already grown) measures the same model floor the startup call
            # does — otherwise the limit would shrink as the cache approaches it.
            active_floor = (mx.get_active_memory()
                            - eng.kv_bytes_per_token * eng.resident_tokens)
            transient = prefill_transient_bytes(eng.kv_bits, eng.prefill_sliced())
            ctx_limit = ram_aware_ctx_limit(
                eng.effective_ctx,
                mx.device_info()["max_recommended_working_set_size"],
                active_floor, eng.kv_bytes_per_token,
                safety=_env_float("CHAD_CTX_SAFETY") or 0.975,
                host_avail_bytes=_host_avail_bytes(),
                slope_factor=_env_float("CHAD_CTX_SLOPE_FACTOR") or 1.0,
                transient_bytes=transient)
            # The governor sets the shape of the whole session and used to explain
            # nothing, which made a wrong pick indistinguishable from a tight box.
            log.info("GOVERNOR ctx_limit=%s | budget=%.2f GB active=%.2f GB "
                     "transient=%.2f GB host_avail=%.2f GB kv=%.0f B/tok",
                     f"{ctx_limit:,}" if ctx_limit else ctx_limit,
                     mx.device_info()["max_recommended_working_set_size"] / 1e9,
                     active_floor / 1e9, transient / 1e9,
                     (_host_avail_bytes() or 0) / 1e9, eng.kv_bytes_per_token)
        except Exception:  # noqa: BLE001 — never let memory probing break startup
            ctx_limit = None
    if not ctx_limit:
        ctx_limit = min(max(4096, eng.effective_ctx - 2048), 120_000)  # old fixed cap
    return ctx_limit


def peek_ctx_limit(model_id, window):
    """The compaction trigger estimated BEFORE the weights load, so the banner can
    advertise the window this session actually gets instead of a native window the box
    cannot hold. Same governor and the same live memory probes as `_compute_ctx_limit` —
    only the two model-side inputs are config/disk estimates rather than measurements
    (`engine.peek_kv_footprint`), and the measured value replaces this the moment load
    returns. Returns None when the estimate isn't available, leaving the caller on the
    old window-derived provisional."""
    if not window:
        return None
    try:
        import mlx.core as mx

        from .engine import peek_kv_footprint
        kv_bpt, weights, kv_bits = peek_kv_footprint(model_id)
        if not (kv_bpt and weights):
            return None
        # The weights are not resident yet, so the host's reclaimable band still counts
        # the pages they are about to take. Subtract them, or this reads the box as
        # roomier than the session will ever see it. The fused-kernel patch is not
        # installed yet either: it installs on every shape it picks 8-bit for, so the
        # sliced floor is expected exactly when the cache will be quantized.
        avail = _host_avail_bytes()
        sliced = bool(kv_bits) and not config.flag("CHAD_NO_PREFILL_SLICE")
        return ram_aware_ctx_limit(
            window, mx.device_info()["max_recommended_working_set_size"],
            weights, kv_bpt,
            safety=_env_float("CHAD_CTX_SAFETY") or 0.975,
            host_avail_bytes=max(0, avail - weights) if avail else None,
            slope_factor=_env_float("CHAD_CTX_SLOPE_FACTOR") or 1.0,
            transient_bytes=prefill_transient_bytes(kv_bits, sliced))
    except Exception:  # noqa: BLE001 — never let a banner estimate break startup
        return None


def _detect_ram_gb():
    """Physical RAM in GiB via sysctl, or None if it can't be read."""
    try:
        out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)
        return int(out.strip()) / (1024 ** 3)
    except Exception:  # noqa: BLE001 — any failure → caller picks the safe (smaller) model
        return None


def _free_disk_gb(path):
    """Free GiB on the filesystem holding `path` (climbing to the nearest existing
    parent), or None if it can't be read — a preflight must never be the crash."""
    import shutil
    p = os.path.expanduser(path)
    while p and not os.path.exists(p):
        parent = os.path.dirname(p)
        if parent == p:
            break
        p = parent
    try:
        return shutil.disk_usage(p).free / (1024 ** 3)
    except OSError:
        return None


def _hf_cached_file(repo_id: str, filename: str) -> Optional[str]:
    """Path of `filename` from `repo_id` in the local Hugging Face cache, or None.

    The hub answers with a path, with None, or with a sentinel recording that the file is
    known NOT to exist upstream. Only a path means the bytes are on this disk, so the
    sentinel is folded into None here, once, for every caller."""
    from huggingface_hub import try_to_load_from_cache
    path = try_to_load_from_cache(repo_id, filename)
    return path if isinstance(path, str) else None


def _platform_id() -> tuple[str, str]:
    """(OS, CPU architecture) as the interpreter reports them, e.g. ("Darwin", "arm64")."""
    return platform.system(), platform.machine()


def _stdin_isatty() -> bool:
    return sys.stdin.isatty()


def _stdout_isatty() -> bool:
    return sys.stdout.isatty()


@dataclass(frozen=True)
class Host:
    """The machine chad runs on and the person at its terminal, as startup reads them.

    Every first-run decision — the Apple Silicon gate, the small-box warning, the disk
    preflight, the cache check, the download consent, the session pick — comes down to one
    of these reads. Each is a callable made at the moment the decision is, so the defaults
    behave exactly like calling `platform`, `sysctl`, `shutil`, the HF cache, `sys.stdin`
    and `input` inline, and a caller can swap any single one without the others."""

    platform_id: Callable[[], tuple[str, str]] = _platform_id
    ram_gb: Callable[[], Optional[float]] = _detect_ram_gb
    free_disk_gb: Callable[[str], Optional[float]] = _free_disk_gb
    cached_file: Callable[[str, str], Optional[str]] = _hf_cached_file
    stdin_isatty: Callable[[], bool] = _stdin_isatty
    stdout_isatty: Callable[[], bool] = _stdout_isatty
    ask: Callable[[str], str] = input


HOST = Host()


def _preflight(backend="mlx", *, host: Host = HOST):
    """chad's default in-process engine runs only on Apple Silicon — MLX has no CPU/CUDA
    build. Hard-stop with a human message instead of letting `uv sync`/import fail
    cryptically elsewhere. The remote backend (`--backend llama`) loads NO MLX —
    only a tokenizer plus HTTP — so it runs anywhere (e.g. inside a Linux
    container reaching a remote server); skip the Apple-Silicon gate for it."""
    if backend == "llama":
        return
    system, machine = host.platform_id()
    if system != "Darwin" or machine != "arm64":
        sys.stderr.write(
            "chad: requires an Apple Silicon Mac (arm64 macOS).\n"
            f"  detected: {system} {machine or '?'}\n"
            "  MLX ships no CPU/CUDA build — there is no supported non-Apple path.\n"
            "  (For a remote engine on this host, use --backend llama.)\n")
        sys.exit(1)


def _resolve(local, repo):
    """Prefer a local copy under models/ (a dir, or the GGUF file itself) over the hub
    when it exists."""
    return local if os.path.exists(local) else repo


def _pick_model(spec=None, *, host: Host = HOST, local_model: str = _LOCAL_MODEL,
                materialize: Callable[[str], str] = gguf_pack.materialize):
    """Resolve the model id and a human label for *why* it was chosen.

    Order: explicit `--model` (`spec`) → CHAD_MODEL → the shipped default. There are no
    size shorthands any more — chad ships exactly one model (2.0.0 retired the Ornith
    35B/9B pair and the RAM-aware pick that chose between them). `auto` still means "the
    default"; anything else is passed through untouched as an HF repo id or local dir.
    The default is the locally-built weights at `local_model` when that directory exists
    (a dev clone), else the Hugging Face repo.

    A box below the 24 GB target is warned about once, on stderr, and then served
    anyway: chad advises, the caller decides.
    """
    # Name the winning source in the reason: it is only ever ambiguous when both the
    # flag and the env var are set, which is exactly when the user needs to be told.
    source = "--model" if spec is not None else "CHAD_MODEL"
    spec = spec or config.env_str("CHAD_MODEL")
    if spec and spec.strip().lower() != "auto":
        # A repo id is `owner/name`; it never starts like a path. Without this a typo'd
        # path falls through to the hub and the user is told to check their connection.
        if spec.strip().startswith((".", "/", "~")) \
                and not os.path.exists(os.path.expanduser(spec.strip())):
            sys.stderr.write(
                f"chad: {source} names a path that does not exist\n"
                f"  cause: {os.path.expanduser(spec.strip())}\n"
                "  fix:   check the path. It can be a model directory or a .gguf file;\n"
                "         a Hugging Face repo id is written owner/name, with no leading\n"
                "         ./ or ~/.\n")
            sys.exit(1)
        gguf = gguf_pack.resolve_file(spec)
        if gguf is not None:
            # A GGUF is one file; the engine reads a model directory. Build the
            # directory (config + tokenizer, no weights) once and load through it.
            try:
                return materialize(gguf), f"GGUF file ({source} override)"
            except Exception as e:  # noqa: BLE001 — wrong model, no network, unwritable cache → guidance
                sys.stderr.write(
                    f"chad: could not prepare the GGUF file '{gguf}'\n"
                    f"  cause: {type(e).__name__}: {e}\n"
                    "  fix:   chad reads GGUF files of Qwen4-35B-A3B: the first split\n"
                    "         (…-00001-of-00002.gguf) with the second beside it. The first\n"
                    "         use of a file fetches its tokenizer (13 MB) and writes under\n"
                    "         ~/.cache/chad, so it needs a network connection once and a\n"
                    "         writable cache.\n")
                sys.exit(1)
        return spec, f"explicitly requested ({source} override)"
    ram = host.ram_gb()
    if ram is None or ram < _MIN_RAM_GB:
        got = "undetectable" if ram is None else f"{ram:.0f} GB"
        sys.stderr.write(
            f"chad: RAM {got}, below the ~{_MIN_RAM_GB:.0f} GB chad is built for. The "
            f"model needs ~15 GB resident plus its KV cache, so expect a small context "
            f"window and possible thrashing. Proceeding.\n")
    return _resolve(local_model, _HF_MODEL), "default"


def _model_download_gb(model_id):
    """Approximate download size in GiB (for the disk preflight and the confirm prompt
    — display honesty, not accounting). A Qwen4 hub GGUF is its two splits
    (`gguf_qwen4.hub_download_gb`; the shipped UD-IQ2_M is 15.1 + 11.5). Any other hub
    GGUF is its file plus a sidecar (`gguf_pack.hub_download_gb`). An arbitrary
    `--model` repo is unknowable ahead of the resolve, so it gets the figure of the
    last packed default, ~7.2 GB of weights plus a bundled drafter."""
    if gguf_qwen4.is_hub_spec(model_id):
        return gguf_qwen4.hub_download_gb(model_id)
    if gguf_pack.hub_spec(model_id) is not None:
        return gguf_pack.hub_download_gb(model_id)
    return 8.3


def _cached_weights_complete(
        model_id, *, cached_file: Callable[[str, str], Optional[str]] = _hf_cached_file) -> bool:
    """Whether the HF cache holds this repo's WEIGHTS, not merely its small files.

    The cheap check ("is config.json cached?") is wrong in the one case that matters.
    A download interrupted after the json/tokenizer blobs land — one ctrl-c on a first
    run — leaves a snapshot that answers yes while holding no tensors at all, so the
    guard returns, and the failure surfaces minutes later inside mlx_lm as a
    FileNotFoundError naming an internal blob path. There is no way back from that
    state except hand-deleting the cache. So verify what the loader will actually
    read: every shard the index names, or a single-file/loose layout on disk. A hub
    GGUF (`owner/repo/file.gguf`) is complete when the file and its drafter/tokenizer
    sidecar are both cached; a Qwen4 one when both splits and the tokenizer are.
    """
    if gguf_qwen4.is_hub_spec(model_id):
        return gguf_qwen4.hub_cached(model_id, cached_file)
    if gguf_pack.hub_spec(model_id) is not None:
        return gguf_pack.hub_cached(model_id, cached_file)
    index = cached_file(model_id, "model.safetensors.index.json")
    if index is not None:
        try:
            with open(index, encoding="utf-8") as f:
                shards = set(json.load(f).get("weight_map", {}).values())
        except (OSError, ValueError):
            return False  # unreadable index: treat as incomplete, re-fetch resumes
        return bool(shards) and all(cached_file(model_id, s) is not None for s in shards)
    if cached_file(model_id, "model.safetensors") is not None:
        return True
    # No index and no conventionally-named file: an unusual layout is not our business
    # to second-guess, so accept any .safetensors already sitting in the snapshot (this
    # is what mlx_lm globs for) rather than forcing a re-download of a working cache.
    config_path = cached_file(model_id, "config.json")
    if config_path is not None:
        import glob
        return bool(glob.glob(os.path.join(os.path.dirname(config_path), "*.safetensors")))
    return False


def _ensure_model(model_id, *, host: Host = HOST):
    """If model_id is a HF repo id not yet in the local cache, confirm and download it
    into ~/.cache/huggingface (shared, resumable, paid once per machine). Local dirs
    and already-cached repos return immediately. Headless (no TTY) auto-downloads.
    Preflights free disk BEFORE starting: a 12 GB download that dies at 70% on a full
    disk is the worst first-run outcome (devex review T2)."""
    if os.path.isdir(model_id):
        return  # a local path — nothing to fetch
    hub = gguf_pack.hub_spec(model_id)
    if hub is None and gguf_pack.resolve_file(model_id) is not None:
        return  # a local GGUF file: nothing to fetch but its tokenizer, at load
    from huggingface_hub import snapshot_download
    if _cached_weights_complete(model_id, cached_file=host.cached_file):
        return  # already in the HF cache
    need_gb = _model_download_gb(model_id)
    # The first load of a 27B hub GGUF saves the converted model beside its pack (the
    # same blocks again, so later starts skip the conversion): the file's size once
    # more. A Qwen4 GGUF loads from the file as it is.
    qwen4 = gguf_qwen4.is_hub_spec(model_id)
    # The converted copy is the model again, less what is read in place (the 27B's
    # drafter and tokenizer sidecar; Qwen4's n-gram table).
    if qwen4:
        repack_gb = need_gb - gguf_qwen4.TABLE_GB
    else:
        repack_gb = need_gb - gguf_pack.SIDECAR_GB if hub is not None else 0.0
    hf_home = os.environ.get("HF_HOME", "~/.cache/huggingface")
    free_gb = host.free_disk_gb(hf_home)
    # need + 2 GB headroom: the HF cache writes temp blobs beside the final files.
    if free_gb is not None and free_gb < need_gb + repack_gb + 2.0:
        copy = (f" + ~{repack_gb:.0f} GB converted copy in ~/.cache/chad"
                if repack_gb else "")
        sys.stderr.write(
            f"\nchad: not enough free disk for the model download\n"
            f"  cause: '{model_id}' needs ~{need_gb:.0f} GB{copy} (+2 GB headroom); "
            f"{free_gb:.1f} GB free at {hf_home}\n"
            "  fix:   free up space, or clear old model revisions: `hf cache ls` /\n"
            "         `hf cache rm` (older CLIs: `huggingface-cli delete-cache`).\n"
            "         Or point CHAD_MODEL at a local model dir on another volume.\n")
        sys.exit(1)
    size = f"~{need_gb:.0f} GB"
    # Say WHICH of the two situations this is. "Downloading again" on a machine the
    # user believes already has the model reads as a bug unless the partial cache is
    # named; only the completed blobs are re-used, so the second run is also shorter.
    partial = hub is None and host.cached_file(model_id, "config.json") is not None
    sys.stderr.write(
        (f"\nchad: the cached copy of '{model_id}' is incomplete (an interrupted "
         f"download left its metadata but not all of its weights).\nResuming — only "
         f"the missing files are fetched, up to {size}.\n" if partial else
         f"\nchad needs the model '{model_id}' "
         f"({size} — minutes on fast fiber, ~20 min on 100 Mbit; resumable).\n"
         "It downloads once into ~/.cache/huggingface and is reused across projects.\n"
         + (f"The first start also saves a converted copy (~{repack_gb:.0f} GB) in "
            "~/.cache/chad, so later starts skip the conversion.\n" if repack_gb else "")))
    if host.stdin_isatty():
        try:
            ans = host.ask("Download now? [Y/n] ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            sys.stderr.write(
                "\nAborted. Nothing was downloaded. Set CHAD_MODEL to a local model "
                "dir to skip the download.\n")
            sys.exit(EXIT_INTERRUPTED)
        if ans and ans not in ("y", "yes"):
            sys.stderr.write(
                "Aborted. Set CHAD_MODEL to a local model dir to skip the download.\n")
            sys.exit(1)
        sys.stderr.write(
            "While you wait: chad works best run from inside a project, on a scoped\n"
            'ask — "fix the failing test in tests/test_x.py" lands; "improve my\n'
            'codebase" flails. (More: '
            'https://github.com/nathansutton/chad/blob/main/docs/troubleshooting.md)\n')
    else:
        sys.stderr.write("[headless: downloading automatically]\n")
    try:
        if qwen4:
            gguf_qwen4.fetch_hub(model_id)  # both splits and the tokenizer
        elif hub is not None:
            gguf_pack.fetch_hub(model_id)  # the file and its sidecar; tqdm to stderr
        else:
            snapshot_download(model_id)  # tqdm progress to stderr
    except KeyboardInterrupt:
        sys.stderr.write(
            f"\nchad: download of '{model_id}' interrupted\n"
            "  fix:   run chad again — the download resumes from the files already "
            "fetched.\n")
        sys.exit(EXIT_INTERRUPTED)
    except Exception as e:  # noqa: BLE001 — offline / gated / typo'd repo / full disk → guidance, not a traceback
        no_space = isinstance(e, OSError) and e.errno == 28
        extra = ("  note:  the disk filled up mid-download — free space and re-run "
                 "(it resumes).\n" if no_space or "No space left" in str(e) else "")
        sys.stderr.write(
            f"\nchad: could not download '{model_id}'\n"
            f"  cause: {type(e).__name__}: {e}\n" + extra +
            "  fix:   check your connection; if the repo is gated, run `hf auth login`.\n"
            "         Or point CHAD_MODEL at a local model dir you've already built.\n")
        sys.exit(1)


def model_load_guidance(model_id: str, err: Exception) -> list[str]:
    """Problem, cause and fix for a model that would not load, as lines. The TUI shows
    the same lines the command line prints."""
    lines = [f"chad: could not load model '{model_id}'",
             f"  cause: {type(err).__name__}: {err}"]
    if "MLX is unavailable" in str(err):
        lines += ["  fix:   the MLX install is broken. Reinstall chad:",
                  "         `uv tool install --force chad-code` (or, in a clone,",
                  "         `uv sync --reinstall-package mlx-metal`)."]
    elif os.path.isdir(model_id):
        lines += ["  fix:   the local model dir looks incomplete or corrupt. Re-build it, or",
                  "         unset CHAD_MODEL to fall back to the Hugging Face download."]
    else:
        lines += ["  fix:   a partial/corrupt download or not enough free RAM. Re-run (the HF",
                  "         download resumes). chad needs ~15 GB resident for weights alone,",
                  "         so close other memory-hungry apps before retrying."]
    return lines


def load_progress_writer(stream=None):
    """An `Engine.load_progress` for a plain terminal: one status line rewritten in
    place on a TTY (cleared when the load says it is done), one line per phase change
    elsewhere, so a log shows the phases without a hundred percentage lines."""
    out = stream or sys.stderr
    tty = out.isatty()
    last_phase = [""]

    def write(note: str) -> None:
        if tty:
            out.write(f"\r  {note}\x1b[K" if note else "\r\x1b[K")
        else:
            phase = note.split(":")[0]
            if note and phase != last_phase[0]:
                out.write(f"  {note}\n")
            last_phase[0] = phase
        out.flush()
    return write


def _fail_model_load(model_id, err):
    """Turn a raw model-load traceback into problem / cause / fix and exit."""
    sys.stderr.write("\n" + "\n".join(model_load_guidance(model_id, err)) + "\n")
    sys.exit(1)


def _fail_backend(err, base_url):
    """A remote backend that dies mid-run used to exit through a bare traceback ending in
    `chad.base_engine.BackendError`, which reads as a chad crash rather than "the server
    you pointed me at isn't answering". Same problem/cause/fix shape as the model-load
    and download failures."""
    msg = str(err)
    sys.stderr.write("\nchad: the remote backend stopped answering\n")
    sys.stderr.write(f"  cause: {msg}\n")
    if "connection failed" in msg.lower():
        sys.stderr.write(
            f"  fix:   nothing is listening at {base_url or 'the base URL'}. Start the\n"
            "         server, check the host/port, and confirm it is reachable from here\n"
            "         (a container needs the server bound to 0.0.0.0, not 127.0.0.1).\n")
    elif "HTTP 401" in msg or "HTTP 403" in msg:
        sys.stderr.write(
            "  fix:   the server rejected the credentials. Pass --api-key-env NAME "
            "naming\n         the env var that holds the key.\n")
    else:
        sys.stderr.write(
            "  fix:   check the server's own logs — it accepted the connection and then\n"
            "         failed the request. A model/tokenizer vocab mismatch is the usual\n"
            "         cause; --tokenizer must name a repo sharing the served vocab.\n")
    sys.exit(1)


def _maybe_home_dir_note():
    """chad snapshots the working directory into context at startup, so the home dir is
    rarely the intended workspace. Nudge once — no exit, no behavior change. Home-dir
    only: guessing "is this a project" from marker files false-positives on legit
    non-git work dirs."""
    if os.getcwd() == os.path.expanduser("~"):
        sys.stderr.write(
            "note: running in your home directory — chad works best inside a project "
            "(cd into one and rerun).\n")


def _pick_session(items, *, ask: Callable[[str], str] = input):
    """Prompt the user to pick one of `items` (from session.list_sessions) by number,
    reading the answer through `ask`. Returns the chosen item, or None to start fresh.
    Requires a TTY — the caller guards that before calling."""
    from . import session
    sys.stderr.write("Resume which session? (this directory's recent sessions)\n")
    for i, it in enumerate(items, 1):
        sys.stderr.write(f"  {i}. {session.describe(it)}\n")
    try:
        raw = ask("session number (blank to cancel): ").strip()
    except (EOFError, KeyboardInterrupt):
        return None
    if not raw:
        return None
    try:
        n = int(raw)
    except ValueError:
        sys.stderr.write("not a number; starting fresh\n")
        return None
    if 1 <= n <= len(items):
        return items[n - 1]
    sys.stderr.write("out of range; starting fresh\n")
    return None


# Real subcommands, dispatched on argv[1] rather than through argparse subparsers.
# The default invocation's positional is a free-form task string, and a subparser layout
# would either shadow it or force `chad -- "some task"`; matching argv[1] exactly keeps
# `chad "prove the parser handles empty input"` a task and `chad prove` a subcommand,
# which is the same rule the old literal-positional dispatch used.
_SUBCOMMANDS = ("prove", "levers")

# What a headless run tells the process that launched it. 0 only when the task ended on
# its own; a script chaining `chad "fix X" && git commit` must not commit a give-up.
EXIT_OK = 0
EXIT_NOT_DONE = 1      # a guard stopped the turn, or every relaunch ran out of budget
EXIT_INTERRUPTED = 130  # 128 + SIGINT, what a shell reports for ctrl-c


class Interrupt:
    """Ctrl-c for the front ends that have no event loop: the first press asks the
    running turn to stop at its next check, the second gives up waiting and raises.

    The agent already stops cleanly when `should_stop` turns true — it ends the step,
    kills a running command's process group and returns. A bare KeyboardInterrupt lands
    wherever Python happens to be and takes the unsaved conversation with it."""

    def __init__(self) -> None:
        self._requested = False

    def requested(self) -> bool:
        return self._requested

    def clear(self) -> None:
        self._requested = False

    def on_sigint(self, signum: int, frame: Optional[FrameType]) -> None:
        if self._requested:
            raise KeyboardInterrupt
        self._requested = True
        sys.stderr.write("\n[interrupting — press ctrl-c again to quit now]\n")

    def install(self) -> None:
        signal.signal(signal.SIGINT, self.on_sigint)


def _exit_status(result: str, stop_kind: Optional[str], budget_note: Optional[str]) -> int:
    """The exit status for a headless task, from how its last turn ended."""
    if result == "[interrupted]":
        return EXIT_INTERRUPTED
    if stop_kind is not None or budget_note:
        return EXIT_NOT_DONE
    return EXIT_OK


# Set by `_main` once the remote backend's URL is resolved, so the top-level BackendError
# handler can name the host that stopped answering. Only the remote backend can raise
# one, and only one engine exists per process, so a module-level value is exact.
_resolved_base_url = None


def _agent_parser():
    ap = argparse.ArgumentParser(
        prog="chad",
        description="Local coding agent for a 24 GB Apple Silicon Mac (MLX, one model, no API key).",
        epilog="subcommands (each takes --help): chad prove · chad levers. "
               "Long-session and unattended-run knobs live in CHAD_* env vars — "
               "see https://github.com/nathansutton/chad/blob/main/docs/configuration.md",
    )
    ap.add_argument("--version", action="version", version=_version_string())
    ap.add_argument("task", nargs="?",
                    help="one-shot task to run headless and exit; omit for the interactive TUI")
    ap.add_argument("-c", "--continue", dest="cont", action="store_true",
                    help="resume the most recent saved conversation for this directory")
    ap.add_argument("--resume", action="store_true",
                    help="list this directory's recent sessions and pick one by number "
                         "(resuming forks: the picked session is never overwritten)")
    ap.add_argument("--plan", action="store_true",
                    help="start in read-only plan mode (investigate and propose, no edits)")
    ap.add_argument("--yolo", action="store_true",
                    help="auto-approve bash/write/edit (skip confirmation prompts)")
    ap.add_argument("--no-think", action="store_true",
                    help="skip the model's <think> reasoning blocks (faster)")
    ap.add_argument("--think-budget", type=int, default=None, dest="think_budget",
                    help="soft-cap each step's <think> run at N tokens, then force-close "
                         "it and continue (escalates when stuck); off by default. Also "
                         "settable via CHAD_THINK_BUDGET.")
    # The unattended-run governor cluster (think ceiling, turn budgets, auto-continue,
    # review pass) is env-only: CHAD_THINK_CEILING / CHAD_TURN_BUDGET_TOKENS /
    # CHAD_TURN_BUDGET_S / CHAD_AUTO_CONTINUE / CHAD_REVIEW_PASS. The only thing that ever
    # sets them is an automated runner, which already builds a CHAD_* env dict, and five
    # knobs no interactive user has wanted were most of what made `--help` unreadable.
    # Backend selection. Default 'mlx' is the in-process engine and the whole point of
    # chad; 'llama' drives a llama.cpp server's raw /completion with token-id prompts +
    # real cache telemetry (see completion_engine.py) — the arm used when chad runs inside
    # a Linux container against a remote server. The MLX path below is untouched
    # when --backend is unset.
    ap.add_argument("--backend", choices=("mlx", "llama"), default="mlx",
                    help="inference backend: 'mlx' (default, in-process KV cache) or "
                         "'llama' (llama.cpp raw /completion, token-id prompts, remote "
                         "server). The remote backend requires --base-url.")
    ap.add_argument("--base-url", dest="base_url", default=None,
                    help="remote-backend base URL: for --backend llama the llama-server "
                         "origin (e.g. http://<host>:8081, also CHAD_LLAMA_BASE_URL).")
    ap.add_argument("--tokenizer", dest="tokenizer", default=None,
                    help="HF repo/dir whose tokenizer to load for a remote backend, when the "
                         "served model id has no tokenizer files (e.g. a GGUF repo). Must "
                         "share the served model's vocab. Also CHAD_TOKENIZER.")
    ap.add_argument("--api-key-env", dest="api_key_env", default=None,
                    help="name of the env var holding the API key for a remote backend; the "
                         "key is read from that var, never passed on the command line.")
    ap.add_argument("--model", default=None,
                    help="which model to load: 'auto' (the shipped default), a "
                         "Hugging Face repo id, a local model dir, or a GGUF (a .gguf "
                         "path or owner/repo/file.gguf). Other weights run "
                         "through the same engine; the tuning is fitted to the shipped "
                         "model, so expect to lose speed, not correctness. "
                         "Also CHAD_MODEL.")
    ap.add_argument("--repl", action="store_true",
                    help="plain line REPL instead of the full-screen TUI")
    # Back-compat: -p/--prompt was the old one-shot spelling, now the positional task;
    # --levers is now `chad levers`.
    ap.add_argument("-p", "--prompt", dest="prompt_flag", help=argparse.SUPPRESS)
    ap.add_argument("--levers", action="store_true", help=argparse.SUPPRESS)
    return ap


def _reject_conflicts(ap: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Flags that cannot both be honoured. Picking one silently runs something the user
    did not ask for — a read-only session that edits, or a REPL that never opens."""
    task = args.task or args.prompt_flag
    if args.plan and args.yolo:
        ap.error("--plan is read-only and --yolo approves everything: choose one")
    if args.cont and args.resume:
        ap.error("-c resumes the most recent session and --resume asks which: choose one")
    if args.repl and task:
        ap.error("a task runs once and exits; --repl is interactive. Drop one of them")
    if args.backend != "llama":
        for flag, value in (("--base-url", args.base_url), ("--tokenizer", args.tokenizer),
                            ("--api-key-env", args.api_key_env)):
            if value:
                ap.error(f"{flag} only applies with --backend llama")


def _prove_parser():
    ap = argparse.ArgumentParser(
        prog="chad prove",
        description="Run the bundled end-to-end smoke test against the shipped model: "
                    "downloads it if needed, drives a real task, and reports what worked.",
    )
    # Hidden, and rejected by prove.run: without it `chad prove --backend llama` would
    # die on "unrecognized arguments" instead of explaining why proving a remote server
    # is incoherent.
    ap.add_argument("--backend", choices=("mlx", "llama"), default="mlx",
                    help=argparse.SUPPRESS)
    return ap


def _levers_parser():
    return argparse.ArgumentParser(
        prog="chad levers",
        description="Print the harness lever registry as JSON and exit. The ablation "
                    "driver enumerates this instead of hardcoding lever names. All "
                    "levers default ON; CHAD_DISABLE=a,b (or 'all') switches levers "
                    "off for a leave-one-out arm.",
    )


def _run_levers():
    """No _preflight and no model: an ablation driver enumerating levers should not need
    an Apple-Silicon box or a loadable model just to read the registry. The registry
    prints even when CHAD_DISABLE is wrong — this is the command a mistyped name sends
    people to."""
    try:
        active = levers.active()
    except levers.UnknownLever as e:
        print(json.dumps({"levers": levers.as_dict(), "active": None}, indent=2))
        sys.stderr.write(f"chad: {e}\n")
        return 1
    print(json.dumps({"levers": levers.as_dict(), "active": active}, indent=2))
    return 0


@dataclass(frozen=True)
class Backend:
    """What a run is assembled from: the MLX engine, the agent loop, and the two
    interactive front ends (plain REPL and full-screen TUI)."""

    engine: Callable[..., "Engine"]
    agent: Callable[..., "Agent"]
    repl: Callable[..., None]
    tui: Callable[..., None]


def _run_tui(engine, ctx_limit, **kw):
    """The full-screen TUI, imported only on the path that opens it (it pulls in
    prompt_toolkit, which a headless run has no use for)."""
    from .tui import run_tui
    run_tui(engine, ctx_limit, **kw)


def _load_backend() -> Backend:
    """Import the engine and agent on first use, not with this module: `chad.engine`
    pulls in mlx_lm and transformers (~0.75 s), which `chad --help`, `--version` and
    `chad levers` would otherwise pay before argparse even runs."""
    from .agent import Agent, repl
    from .engine import Engine
    return Backend(engine=Engine, agent=Agent, repl=repl, tui=_run_tui)


def main(argv=None, *, host=HOST, load_backend=_load_backend,
         interrupt: Optional[Interrupt] = None):
    """Console entrypoint. Wraps `_main` only to turn a backend fault that escaped the
    agent's retry loop into guidance — it can surface from the one-shot, --repl, or TUI
    path alike, and all three would otherwise exit through a raw traceback.

    `host` is the machine and terminal startup reads; `load_backend` is called once
    argparse and the subcommands are through, and returns what the run is built from.
    `interrupt` is the ctrl-c flag the one-shot and --repl paths poll; None installs a
    fresh one as the SIGINT handler, and a test passes its own to press it by hand."""
    try:
        return _main(argv, host, load_backend, interrupt)
    except BackendError as e:
        _fail_backend(e, _resolved_base_url)
    except KeyboardInterrupt:
        sys.stderr.write("\nchad: interrupted.\n")
        return EXIT_INTERRUPTED


def _main(argv, host, load_backend, interrupt):
    global _resolved_base_url
    argv = list(sys.argv[1:] if argv is None else argv)
    sub = argv[0] if argv and argv[0] in _SUBCOMMANDS else None
    if sub == "levers":
        _levers_parser().parse_args(argv[1:])
        sys.exit(_run_levers())
    if sub == "prove":
        from . import prove
        sys.exit(prove.run(_prove_parser().parse_args(argv[1:]), host=host))

    ap = _agent_parser()
    args = ap.parse_args(argv)
    _reject_conflicts(ap, args)
    if args.levers:  # deprecated spelling of `chad levers`
        sys.exit(_run_levers())

    # Fail fast on a typo'd CHAD_DISABLE, not mid-run: an unrecognized lever
    # means the harness would run unmodified while an ablation reports "no effect".
    try:
        levers.validate_env()
    except levers.UnknownLever as e:
        sys.stderr.write(f"chad: {e}\n")
        sys.exit(1)
    _check_numeric_env()
    _preflight(args.backend, host=host)  # Apple Silicon only for MLX; remote runs anywhere
    # --think-budget reaches the TUI/REPL Agents through the same env knob
    # their __init__ reads, so the flag works on every entrypoint, not just headless.
    if args.think_budget is not None:
        os.environ["CHAD_THINK_BUDGET"] = str(args.think_budget)
    # The wall budget is read here as well as in Agent.__init__ because the one-shot
    # relaunch/review logic below does its own arithmetic against it (how much of the
    # TASK deadline is left), not just per-turn enforcement.
    turn_budget_s = config.env_float("CHAD_TURN_BUDGET_S")
    task = args.task or args.prompt_flag
    # --model / CHAD_MODEL, else the shipped default; local-dir-preferred, HF fallback.
    model_id, why = _pick_model(args.model, host=host)

    # Advanced, rarely-touched knobs live in env vars to keep the CLI sane:
    #   CHAD_MAX_CONTEXT       YaRN-extend the window (e.g. 131072 for 128k)
    #   CHAD_CTX_LIMIT         prompt-token budget before old tool outputs compact
    #   CHAD_KV_BITS           KV cache quantization; default AUTO (8-bit where the
    #                          fused kernel covers the model, as it does the shipped
    #                          one). 0 forces the fp16 cache.
    #   CHAD_KV_CACHE_MAX_GB   cap the on-disk KV cache (LRU-evict above it); 0 = unlimited
    # Unattended-run governor (harness-only; the matching flags are hidden):
    #   CHAD_THINK_CEILING  CHAD_TURN_BUDGET_TOKENS  CHAD_TURN_BUDGET_S
    #   CHAD_AUTO_CONTINUE  CHAD_REVIEW_PASS
    max_context = _env_int("CHAD_MAX_CONTEXT")
    kv_bits = _env_int("CHAD_KV_BITS")

    # On-disk KV warm-start of the stable system+tools prefix.
    cache_dir = os.path.expanduser("~/.cache/chad/kv")
    kv_cache_max_gb = _env_int("CHAD_KV_CACHE_MAX_GB")
    kv_cache_max_bytes = (kv_cache_max_gb if kv_cache_max_gb is not None else 8) * 1024**3

    backend = load_backend()

    if args.backend == "llama":
        # Drive the chad harness against a remote llama.cpp server instead
        # of the in-process MLX engine. Only a tokenizer is loaded locally (to render
        # prompts); generation is proxied over HTTP. Weights are NOT downloaded (we
        # don't run them here). The MLX default path is untouched.
        tokenizer_id = args.tokenizer or config.env_str("CHAD_TOKENIZER")
        api_key = os.environ.get(args.api_key_env, "") if args.api_key_env else ""
        from .completion_engine import CompletionEngine
        base_url = args.base_url or config.env_str("CHAD_LLAMA_BASE_URL")
        if not base_url:
            sys.stderr.write("chad --backend llama needs --base-url (or "
                             "CHAD_LLAMA_BASE_URL), e.g. http://<host>:8081\n")
            sys.exit(1)
        _resolved_base_url = base_url
        # effective_ctx 0 = auto: load() reads the server's /props n_ctx so chad's
        # window matches the wall the server actually enforces.
        eng = CompletionEngine(model_id=model_id, base_url=base_url, api_key=api_key,
                               tokenizer_id=tokenizer_id,
                               effective_ctx=max_context or 0)
        sys.stderr.write(f"backend={args.backend} · base_url={base_url} · model={model_id} "
                         f"(tokenizer local, generation proxied) ...\n")
    else:
        # first-run download-on-consent if it's an uncached HF repo
        _ensure_model(model_id, host=host)
        eng = backend.engine(
            model_id=model_id,
            kv_bits=kv_bits,
            max_context=max_context,
            cache_dir=cache_dir,
            kv_cache_max_bytes=kv_cache_max_bytes,
        )

    # Mode preset first, explicit env second — so CHAD_* always wins. `--no-think`
    # switches the whole recipe, not just the reasoning block: see NONTHINKING_SAMPLER
    # for why running it on the thinking recipe is the documented repetition case.
    apply_sampler_preset(eng, thinking=not args.no_think)
    apply_sampler_env(eng)

    # The full-screen TUI loads the 15 GB of weights on a BACKGROUND thread so the banner
    # + input come up in ~0.6 s and you can read/queue while it loads (the load itself is
    # disk-bound and can't be made faster). Headless one-shot and the plain --repl still
    # load synchronously — there's nothing to interact with until the model answers, and
    # a background download prompt would be worse than a blocking one. The remote
    # backend only loads a tokenizer (cheap), so it stays synchronous too.
    background = args.backend == "mlx" and not task and not args.repl

    ctx_limit = None
    if not background:
        if args.backend == "mlx":
            sys.stderr.write(f"loading {os.path.basename(model_id.rstrip('/'))} [{why}] ...\n")
            eng.load_progress = load_progress_writer()
        try:
            load_s = eng.load()
        except KeyboardInterrupt:
            sys.stderr.write("\nchad: interrupted while loading the model.\n")
            sys.exit(EXIT_INTERRUPTED)
        except Exception as e:  # noqa: BLE001 — convert any load failure into guidance
            _fail_model_load(model_id, e)
        ctx_limit = _compute_ctx_limit(eng)
        sys.stderr.write(f"ready in {load_s:.1f}s | context {eng.effective_ctx} tokens "
                         f"(compact at {ctx_limit})\n")

    start_mode = "plan" if args.plan else ("yolo" if args.yolo else "normal")
    thinking = not args.no_think

    # Live per-turn ctx-limit recheck: the startup number was
    # computed on whatever the box looked like at load; Docker/harbor/browsers
    # changing the physical free band mid-session changes what is safe. MLX
    # backend only — the remote backend holds no local KV.
    ctx_limit_fn = (lambda: _compute_ctx_limit(eng)) if args.backend == "mlx" \
        and not _env_int("CHAD_CTX_LIMIT") else None

    # Resume seeds a FRESH Agent's messages; that Agent mints a new session_id, so the
    # picked/newest session is copied, never overwritten (implicit fork).
    #   --resume : list recent sessions and pick by number (needs a TTY).
    #   -c       : the most recent session (unchanged simple case).
    resume = None
    resume_kv = None   # the saved session's KV checkpoint, when it was quit cleanly
    resume_meta = None  # its `meta`: the harness's own facts about the conversation
    if args.resume:
        from . import session
        items = session.list_sessions(os.getcwd(), limit=session.RETAIN)
        if not items:
            sys.stderr.write("no saved sessions for this directory; starting fresh\n")
        elif not host.stdin_isatty():
            sys.stderr.write("chad --resume needs an interactive terminal to pick a "
                             "session; use -c to resume the most recent one.\n")
            sys.exit(1)
        else:
            pick = _pick_session(items, ask=host.ask)
            if pick:
                data = session.load_session(os.getcwd(), pick["session_id"])
                if data:
                    resume = data["messages"]
                    resume_kv = session.kv_ref(data)
                    resume_meta = data.get("meta")
                    sys.stderr.write(f"resuming (forked): {session.describe(pick)}\n")
                    for ln in session.recap(resume):
                        sys.stderr.write(f"  » {ln}\n")
    elif args.cont:
        from . import session
        items = session.list_sessions(os.getcwd(), limit=1)
        data = session.load_session(os.getcwd(), items[0]["session_id"]) if items else None
        if data:
            resume = data["messages"]
            resume_kv = session.kv_ref(data)
            resume_meta = data.get("meta")
            sys.stderr.write(f"resuming (forked): {session.describe(items[0])}\n")
            for ln in session.recap(resume):
                sys.stderr.write(f"  » {ln}\n")
        else:
            sys.stderr.write("no saved session for this directory; starting fresh\n")

    if task:
        # A one-shot run is inherently unattended: the interactive confirm prompt
        # reads from stdin, which EOFs with no TTY and would abort every edit. So
        # auto-approve mutating tools unless the user asked for read-only --plan.
        run_mode = start_mode
        if run_mode == "normal" and not host.stdin_isatty():
            run_mode = "yolo"
            sys.stderr.write("[headless: auto-approving tools (use --plan for read-only)]\n")
        if run_mode == "yolo":
            from . import seatbelt
            notice = seatbelt.yolo_notice()
            if notice:
                sys.stderr.write(f"[{notice}]\n")
        from . import render
        # Piped or redirected: the answer is what the caller wants on stdout; the trace
        # of how the model got there goes to stderr.
        piped = not host.stdout_isatty()
        emit = render.piped_emit if piped else None
        stop = interrupt or Interrupt()
        if interrupt is None:
            stop.install()
        agent = backend.agent(eng, yolo=(run_mode == "yolo"), ctx_limit=ctx_limit,
                              mode=run_mode, thinking=thinking, resume=resume, persist=True,
                              resume_kv=resume_kv, resume_meta=resume_meta,
                              think_budget=args.think_budget,
                              turn_budget_s=turn_budget_s, ctx_limit_fn=ctx_limit_fn,
                              emit=emit, should_stop=stop.requested)
        # Wall time across ALL of this task's turns (initial + any auto-continue
        # relaunches), measured against the wall budget to decide the early-finish review.
        task_start = time.monotonic()
        try:
            result = agent.run_turn(task)
            # If the turn hard-stopped on a budget (governor token/wall budget, the
            # step cap's final window landing nothing, or the no-empty-diff gate),
            # optionally relaunch a FRESH turn (new context + reset KV cache) seeded with the
            # deterministic progress note — shedding both the ramble and the huge prefill the
            # stuck model dragged. Unattended runs default to 2 relaunches: headless is
            # exactly where nobody can say 'continue', and a banked half-done task otherwise
            # ships as an empty diff — the measured bail signature.
            auto_continue = config.env_int("CHAD_AUTO_CONTINUE")
            continues = auto_continue if auto_continue is not None \
                else (2 if run_mode == "yolo" else 0)
            used_continues = 0
            while agent.budget_note and not stop.requested():
                # Base allowance first; past it, keep granting fresh attempts while most
                # of the task wall is still unspent (bounded by AUTO_CONTINUE_TOTAL_CAP) —
                # the fixed base is wall-blind: a long build task gave up after 3
                # step-capped turns with 94.7% of a 12000s budget still unused.
                if continues > 0:
                    continues -= 1
                elif (auto_continue is None and turn_budget_s
                        and guardrails.replenish_continue(
                            turn_budget_s, time.monotonic() - task_start,
                            used_continues)):
                    sys.stderr.write("[governor] wall budget mostly unspent — granting an "
                                     "extra continue\n")
                else:
                    break
                used_continues += 1
                note = agent.budget_note
                # The wall budget is a TASK-level deadline (the harness SIGKILLs the whole chad
                # process), not a per-turn one: a relaunch must inherit only the wall time that
                # REMAINS, or the governor / wrap-up / hard-abort windows (measured from each
                # turn's own start) never open before the process is killed — the relaunched
                # turn rides to a mid-work SIGKILL with nothing landed. With no wall budget set
                # (interactive/unmetered), there is no deadline: keep the old fresh-None budget.
                if turn_budget_s:
                    relaunch_s = guardrails.relaunch_budget(
                        turn_budget_s, time.monotonic() - task_start)
                    if relaunch_s is None:
                        sys.stderr.write("[governor] previous turn ran out of budget; too "
                                         "little wall left to relaunch — stopping\n")
                        break
                else:
                    relaunch_s = None
                sys.stderr.write("[governor] previous turn ran out of budget/steps; continuing "
                                 "fresh with a progress note\n")
                # A deterministic (temp-0) stall replays itself verbatim on retry — the
                # measured 3/3 byte-identical failing reps. Give the relaunch a
                # sampling distribution so it can take a different path.
                eng.temp = max(eng.temp, 0.6)
                eng.reset()
                agent = backend.agent(eng, yolo=(run_mode == "yolo"), ctx_limit=ctx_limit,
                                      mode=run_mode, thinking=thinking, persist=True,
                                      think_budget=args.think_budget,
                                      turn_budget_s=relaunch_s, ctx_limit_fn=ctx_limit_fn,
                                      emit=emit, should_stop=stop.requested)
                result = agent.run_turn(f"{task}\n\n[{note}]")
            # Early-finish self-review: if the task settled CLEANLY (no
            # banked budget note) with more than 30% of the wall budget still unspent, relaunch
            # ONE fresh-context turn to independently verify the deliverables — the fresh KV
            # cache sheds the poisoned context that convinced the first attempt it was done,
            # catching the confident-wrong `done`. Off unless armed (--review-pass /
            # CHAD_REVIEW_PASS) and a wall budget is set, so interactive/unmetered runs and
            # clean A/B baselines never trigger it.
            review_armed = config.flag("CHAD_REVIEW_PASS")
            elapsed = time.monotonic() - task_start
            if review_armed and not stop.requested() and guardrails.review_pass_should_fire(
                    not agent.budget_note, turn_budget_s, elapsed):
                # The review turn respects the SAME task deadline: give it only the wall time
                # that remains, floored, so its own governor/wrap-up can't blow past the cap.
                review_budget = max(30.0, turn_budget_s - elapsed)
                sys.stderr.write(f"[review] task finished with {turn_budget_s - elapsed:.0f}s "
                                 "of budget left; running one fresh-context verification pass\n")
                eng.reset()
                agent = backend.agent(eng, yolo=(run_mode == "yolo"), ctx_limit=ctx_limit,
                                      mode=run_mode, thinking=thinking, persist=True,
                                      think_budget=args.think_budget,
                                      turn_budget_s=review_budget, ctx_limit_fn=ctx_limit_fn,
                                      emit=emit, should_stop=stop.requested)
                result = agent.run_turn(task + guardrails.REVIEW_PASS_PROMPT)
        finally:
            # An interrupt, or a crash mid-turn, must not lose the thread `chad -c` resumes;
            # `agent` is whichever relaunch is current.
            agent.save()
        if piped:
            sys.stdout.write(render.strip_ansi(result).rstrip("\n") + "\n")
        return _exit_status(result, agent.stop_kind, agent.budget_note)
    elif args.repl:
        stop = interrupt or Interrupt()
        if interrupt is None:
            stop.install()
        backend.repl(eng, mode=start_mode, yolo=args.yolo, ctx_limit=ctx_limit,
                     resume=resume, thinking=thinking, ctx_limit_fn=ctx_limit_fn,
                     should_stop=stop.requested, clear_stop=stop.clear, resume_kv=resume_kv,
                     resume_meta=resume_meta)
    else:
        from .engine import peek_context_window
        _maybe_home_dir_note()
        # Cheap config-only window for the banner + a provisional compaction limit, both
        # shown instantly; `finalize` runs the real load on the TUI's background thread and
        # returns (load_s, ctx_limit) once weights are in.
        window = peek_context_window(model_id, max_context)
        # The banner states the EFFECTIVE window — what the RAM governor will hand this
        # session — not the model's native one. On a box where the two differ by 2.5x,
        # advertising the native number is advertising context the run cannot spend.
        provisional = ctx_limit or _env_int("CHAD_CTX_LIMIT") \
            or peek_ctx_limit(model_id, window) \
            or min(max(4096, (window or 32768) - 2048), 120_000)

        def finalize():
            load_s = eng.load()
            return load_s, _compute_ctx_limit(eng)

        backend.tui(eng, provisional, mode=start_mode, thinking=thinking, resume=resume,
                    ctx_window=provisional, native_ctx=window, finalize=finalize,
                    ctx_limit_fn=ctx_limit_fn, resume_kv=resume_kv, resume_meta=resume_meta,
                    describe_load_error=lambda e: model_load_guidance(model_id, e))


if __name__ == "__main__":
    sys.exit(main())
