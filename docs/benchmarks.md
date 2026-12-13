# Throughput & performance

Three numbers decide whether a local agent feels responsive: prefill speed, decode speed,
and the per-step cost once the cache is warm. Every number here is a hardware measurement
you can reproduce on your own Mac. Nothing here is a score against anyone else: chad's
premise is a 24 GB laptop, and the only comparisons that honour it are between engines on
that laptop. The engineering behind the numbers is in [design](design.md).

## Reproduce it yourself

```bash
uv run chad-bench                       # default: 5000-token prefill, 128-token decode
uv run chad-bench --prefill-tokens 8000 --gen-tokens 256
uv run chad-bench --chunk 1024          # force a prefill chunk size
uv run chad-bench --agentic             # the truncated-turn cache miss, below
uv run chad-bench --replay              # three real coding turns: tok/s and the share of drafts accepted
uv run chad-bench --replay run.json     # the same over agent steps of a recorded trajectory (CHAD_TRAJECTORY)
```

It drives the real engine on the real model and reports three things: cold prefill (how
fast the model reads a fresh prompt, the bill a naive loop pays every step), decode (how
fast it writes, bandwidth-bound and roughly constant), and the warm step (how few tokens
a follow-up turn has to prefill once the prefix cache is warm).

`--agentic` seeds a large context (`--context-tokens`, default 24,000) and reproduces the
case where a step ends mid-`<think>` and the next prompt is no longer an extension of the
cache, reporting the re-prefill that step pays with and without the fix.

## Measured throughput (M4 Pro, 24 GB)

The shipped model, **Qwen4-35B-A3B as Unsloth's `UD-IQ2_M` GGUF**. 5,000-token cold
prompt, 128-token decode:

| | Prefill (cold) | Decode |
|---|---|---|
| default (drafting, up to 7 tokens a round) | ~415 tok/s | over 100 tok/s |
| drafting capped at 5 (`CHAD_MTP_DRAFT=5`) | ~415 tok/s | 103 tok/s, every draft accepted |
| drafting capped at 3 (`CHAD_MTP_DRAFT=3`) | ~415 tok/s | 86 tok/s, every draft accepted |
| no drafting (`CHAD_MTP_DRAFT=0`) | ~415 tok/s | 38 tok/s |

> Measured with `chad bench` on main in December 2026, across the commits that built the
> drafting path. Prefill ran between 406 and 428 tok/s across those runs. The capped rows
> are from the commit before the default crossed 100 (`7ce2126`, where the default read
> 98). Run it on yours; these are hardware numbers, not scores.

**Prefill is four times the previous model's**, on more parameters. Qwen4 is a
mixture-of-experts model: each layer holds 256 experts and a token is routed through 8 of
them plus one shared expert, so reading a token touches about 3B of the 35B parameters.
The 27B before it was dense and read all of them.

**Decode is the drafter's.** One token at a time the model writes at 38 tok/s. The file
also carries a multi-token-prediction block, one more layer that guesses the tokens after
the next one. chad drafts up to seven tokens with it, checks them all in a single forward
of the main model, and keeps the ones the model would have chosen itself, so the output is
the model's own at any temperature. How that is made cheap is
[below](#why-decode-sits-where-it-does).

**The drafted decode figure is a ceiling.** `chad-bench` continues a tiled block of code,
and the drafter guesses nearly all of it. A coding turn is reasoning and then a tool call
or a file, and fewer drafts are right there. `chad-bench --replay` decodes real turns
(three built-in ones over one of chad's own modules, or the agent steps of a trajectory
you recorded) and reports tok/s with the share of drafts accepted, reasoning and action
apart. That is the number a session lives at. No Qwen4 figure for it is published here yet.

## The agentic-loop win: read the new tokens, not the transcript

At ~415 tok/s a 5,000-token transcript takes about 12 s to read cold. The next step only
appends the model's reply, a tool call and its output, so with the prefix cache the
follow-up turn reads just the appended tokens.

```
cache-less backend:  re-read all ~5,100 tokens  ->  ~12 s of dead air, every step
chad (prefix cache): read the ~16 new tokens    ->  well under a second, every step
```

The gap widens with the transcript: at 40,000 tokens the cold read is over a minute and a
half and the warm step is unchanged. That is the reason a local model can feel like an
agent instead of a batch job. Why the cache is append-only is in
[design](design.md#the-cache-only-appends). `chad-bench` prints the warm step's time on
your Mac as its third number.

Across sessions chad also checkpoints the system+tools KV prefix to disk and reloads it
when you next start, so that prefix is read once, ever. There are two checkpoints: the
full prefix, which a restart in the same project restores outright, and its
project-independent head (the tool schemas and behavioural prompt), which any directory
restores before reading only its own cwd, listing and docs tail. Both survive restarts
and are invalidated exactly when the text they cache changes. The banner's
`[warm start: N prefix tokens from disk cache]` line (or
`[…; M project tokens prefilled in S s]` for the head-only case) says which turn you are
about to have.

## Why decode sits where it does

A decode step streams the weights it uses through the chip once. On a dense model that is
all of them; on this one it is the routed experts, the attention and deltanet projections,
and the 350 MB output matrix. Three things decide the speed.

- **The serial step (38 tok/s).** Every tensor stays in its GGUF blocks and chad's Metal
  kernels decode them in place. The picked experts are read straight from the quantized
  stack, each layer's decode step is compiled so its small ops fuse, and the n-gram
  table's rows are hashed and read on the host so the GPU never waits for them.
  `CHAD_NO_FASTPATH=1` is the A/B arm for the compiled step.
- **What a round of drafting costs.** A round is the drafts plus one verify. On this
  M4 Pro a round that drafts 3 tokens costs about 1.8 serial steps and one that drafts 5
  about 2.2, and they commit 4 and 6 tokens when every draft is right. Each draft scores
  65,536 rows of the output matrix (the tokens a coding agent writes, plus the turn's own)
  instead of all 248,320; the verify decides the output, so this only changes which
  drafts get proposed. `CHAD_MTP_HEAD=0` scores the whole matrix.
- **What a wrong draft costs.** The verify has already computed everything about the
  tokens before the wrong one, so the caches are put back to that point from what it
  recorded, without a second forward. A per-round schedule also picks how many tokens to
  draft from the acceptance and the round times it has measured, so text the block drafts
  badly is drafted shallow or not at all.

Isolated kernel speedups oversell: trust steady-state `chad-bench` tok/s, not
microbenchmarks. You do not tune any of this: chad picks the KV bit width and the draft
depth at startup and as it runs. MLX's own runtime knobs are left alone, since every
setting of `MLX_METAL_FAST_SYNCH` and the command-buffer limits measured slower than the
defaults.

## Two throughput levers

**Thinking.** This is a reasoning model, and reasoning is most of what it generates on a
coding task (65% of the tokens across the 36 tasks of the previous model's published run,
`q3kxl-chad-h36`). Those tokens are wall clock. `--no-think` skips them and is the most
effective time-to-done lever on well-scoped work; thinking stays on by default because it
helps on harder tasks.

**Drafting depth.** `CHAD_MTP_DRAFT` caps how many tokens a round drafts (default 7, the
schedule picks below it), and `CHAD_NO_MTP=1` leaves the block unloaded and decodes
serially. Prompt-lookup decoding stays off for this model.

# The previous model: Qwen3.8-27B (chad 2.5.0 and earlier)

Everything below was measured on the model chad shipped through 2.5.0, a dense 27B with a
separate DFlash2 drafter, and has not been re-measured on Qwen4. It stays because the
comparisons are the published record for that model and the methods carry over.

| Model | Prefill (cold) | Decode | Warm-step prefill |
|---|---|---|---|
| Qwen3.8-27B `UD-Q3_K_XL` GGUF | 104 tok/s | 46.1 tok/s | 0.51 s (16 tok) |
| same, serial (`CHAD_NO_DFLASH=1`) | 105 tok/s | 11.6 tok/s | 0.51 s (16 tok) |

> chad 2.3.0 (`ca0598a`), M4 Pro, 24 GB.

Across the 36 agent tasks of a published polyglot run
([`q3kxl-chad-h36`](../benchmarks/polyglot/RUNS.md)) the median trial decoded at
21.2 tok/s against the 46 above: the gap between a benchmark's text and a session's.

## Same model, same Mac, stock engine

What chad's engine bought over a generic tool pointed at the same 27B weights on the same
laptop. Both read Unsloth's `UD-Q3_K_XL` GGUF, and both can speculate with the same
DFlash2 drafter. One engine resident at a time, each measured with its own native
benchmark on a 512-token prompt and a 128-token generation:

| Engine | Prefill | Decode | Speculative decoding |
|---|---|---|---|
| llama.cpp `llama-bench` (build 10470) | 102 tok/s | 10.9 tok/s | off |
| llama.cpp `llama-server` (build 11184), serial | 96 tok/s | 11.4 tok/s | off |
| llama.cpp `llama-server` (build 11184) | 95 tok/s | 11.1 tok/s | DFlash2 drafter (Q4_K_M GGUF), 96.5% accepted |
| **chad**, serial (`CHAD_NO_DFLASH=1`) | 102 tok/s | 11.7 tok/s | off |
| **chad**, default | 101 tok/s | **48.2 tok/s** | DFlash2 block drafter |

Ollama was measured once on the same GGUF (0.32.15, `FROM`-only Modelfile, temperature 0)
at 96 / 10.9 tok/s, the llama.cpp number as expected; it runs llama.cpp underneath.
Reproduce the rows with `benchmarks/stock/stock.py` ([README](../benchmarks/stock/README.md));
the measured rows are committed under `benchmarks/stock/_runs/`.

- **Prefill is a wash.** A dense 27B reads every parameter for every prompt token on
  either engine.
- **Serial decode is a wash.** Same bytes, same bandwidth wall. Decoding the GGUF's
  codebook formats, not kernel dispatch, is what bounds it.
- **The drafter is the gap, and the verify pass decides it.** llama.cpp runs the same
  drafter and accepts 96.5% of what it proposes, yet decodes no faster, because its Metal
  path runs an 8-token verify batch at ~6.4× the cost of a serial step (`llama-bench -p
  1,2,4,8,16 -n 0`: 11.3 / 12.8 / 13.6 / 14.0 / 45.5 tok/s, recorded in
  `_runs/llama-dflash.json`), so no acceptance rate can pay for the round. chad's whole
  round at the same width costs ~2.0 serial steps. llama.cpp's DFlash2 PR reports ~1.8× on
  an M5 Pro with a Q4_K_M target, so this measures this GGUF on this Mac, not llama.cpp's
  DFlash2 in general.
- **The per-step cost in an agent loop is what no single-shot benchmark shows.** Both
  engines can reuse a prompt prefix; chad keeps the transcript a strict token-prefix of
  the live cache by construction, across compaction and across sessions.

## The warm start, measured

On that model a 5,000-token transcript prefilled cold in ~48 s and the warm follow-up
step in ~0.55 s. Across sessions, with the ~2.8k-token system+tools prefix restored from
its disk checkpoint, one fixture and one ask:

| | cold (first session in a project) | warm (checkpoint hit) |
|---|---|---|
| ask → first tool call | 75.6 s | **5.5 s** |
| whole turn | ~103 s | **31.4 s** |

## Where its decode sat

Dense weights stream through the chip once per token, so `tok/s ≈ bandwidth / resident
bytes`: 13.2 GB against this M4 Pro's ~273 GB/s, with the GGUF's codebook formats holding
the serial step at ~12 tok/s. The fast path (`mlx_fastpath.py`) fused each layer's
same-input projections and compiled the one-token step; `mlx_qsdpa.py` fused attention
over the 8-bit KV cache (8% at 8k context and 30% at 38k over dequantizing the cache). The
DFlash2 block drafter, a 1.9B model reading the main model's residual stream at five
layers, proposed a block of tokens in one forward; a round cost ~2.0 serial steps from
depth 2 to a full block of 8.

## Nine harnesses, one laptop

The rows above are engine numbers. What a person feels once an agent loop sits on top
turned out to be decided by the harness: a grid ran nine coding agents (pi, opencode,
chad, deepseek-harness, goose, mini-swe-agent, crush, cline, codex) against one
`llama-server` on the same GGUF and the same eight Exercism tasks, recording from the
server's side what each harness made it read. On this laptop the first token arrives 13 s
or 238 s after you press enter depending on the harness, and a later turn waits 1 s or
39 s, on the same weights. The grid, its method and every row are archived at the tag
[`archive/matrix-nine-harnesses`](https://github.com/nathansutton/chad/tree/archive/matrix-nine-harnesses/benchmarks/matrix).

---

*Correctness is measured by [`benchmarks/polyglot`](../benchmarks/polyglot/README.md):
215 exercises in six languages, run by the shipped agent on the laptop. Its pass rates are
not quoted here, because its job is telling two builds apart with a paired test, not
ranking chad. Every published run, trajectories included, is in the
[dataset of eval runs](https://huggingface.co/datasets/nathansutton/chad-polyglot-runs).*
