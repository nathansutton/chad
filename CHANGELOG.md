# Changelog

Notable, user-visible changes.

## [Unreleased]

**The model is Qwen4-35B-A3B: a new download.** chad's one model is now Unsloth's
`UD-IQ2_M` GGUF of Qwen4-35B-A3B, read natively like the 27B before it. The first run
downloads ~27 GB (the model, 15.1 GB, and its n-gram table, 11.5 GB, which stays on disk
and is memory-mapped) and writes a ~15 GB converted copy, so it wants about 44 GB free.
There is no drafter sidecar: the model's own multi-token-prediction block drafts.

On an M4 Pro with 24 GB, `chad bench` reads a 5,000-token prompt at ~415 tok/s (the 27B
read at ~104) and decodes at over 100 tok/s (the 27B at 46), against 38 with drafting
off. The bench's text drafts almost perfectly; `chad bench --replay` is new and decodes
real coding turns, reporting tok/s with the share of drafts accepted.

- **Qwen3.8-27B no longer loads.** Its kernels were not ported to the mlx-lm Qwen4 needs.
  A 27B GGUF or pack is refused with a message that names `uvx chad-code==2.5.0`.
- New switches: `CHAD_NO_MTP`, `CHAD_MTP_DRAFT` (default 7), `CHAD_MTP_HEAD` (default
  65536), `CHAD_QWEN4_DENSE_EXPERTS`. The `CHAD_DFLASH_*`, `CHAD_*QSDPA*` and
  `CHAD_*QMM*` switches are the 27B's and do nothing on Qwen4.
- `CHAD_REASONING_EFFORT` takes `off`, `low`, `high` or `xhigh` on this model.
- The stock-engine comparison (`benchmarks/stock/`, and its table in
  `docs/benchmarks.md`) is gone. It measured the 27B against llama.cpp; Qwen4 has no
  like-for-like run yet, so the docs quote no numbers against another engine.

## [2.5.0] — 2026-10-31

The model is unchanged: no re-download.

Against 2.4.0 on the 30-task Linux pool (3 reps each, same server and model), 2.5.0 passed
89/90 to 88/90: one task up, none down. Both of 2.4.0's failures were a think that ran
into the wall; 2.5.0 had none, and its one failure fell during a tool call. Wall clock was
1.07x, all but 2% of it one task (`javascript/complex-numbers`) whose occasional long
rep shows up in every arm.

**The think ceiling is on by default, at 2048 tokens.** Every wall-cap failure in the
published polyglot runs was one `<think>` that never closed: 13 of 20 were killed
mid-think, two more right after a 5–7k-token think. `CHAD_THINK_CEILING` force-closes
the block past N tokens and keeps decoding the action in the same step, and was off.
A paired A/B on the 30-task pool (`gv-base` vs `gv-ceil2048`, 3 reps each) put 2048 at
90/90 against 88/90: the never-pass task flipped up, nothing flipped down, 0.92x the
wall and 0.87x the generated tokens. The ceiling fired 31 times in 20 trials and every
salvaged step went straight to a `write`, `edit`, `bash` or todo. `CHAD_THINK_CEILING=0`
restores the old behaviour. Every `trials.jsonl` row now also says how the trial ended
(`stop: {kind, step, where}`; engine failures are `infra` rows a resume redoes and
`stats.py compare` leaves out), and `trace.py --autopsy` reports each trial's longest
think and what a ceiling would have cut.

**GGUFs of the qwen35 family from other converters load.** The loader required a BOS id
in the header and quantized GDN gate projections, which held for Unsloth's files but
not for bartowski's or Ornith's own: Qwen prepends no BOS, so those converters omit the
key, and bartowski's also leaves the 32-row `ssm_alpha`/`ssm_beta` gates as F32. A
missing BOS id now falls back to the padding id (the same `<|endoftext|>` the donor
config names for both), and a float gate takes the dense path it already had for small
projections. A large float projection is still refused. The shipped model's files are
unaffected.

**A tool call whose arguments mention the reasoning tags is parsed whole.** The parser
removed every `<think>…</think>` span from a turn before reading its calls, including
one spelled out inside an `edit`'s old/new text, so the middle of the call vanished and
chad could not edit about sixty lines of its own source (the selfsearch improver found
this; its fix did nothing). Reasoning is now removed only outside closed tool-call
blocks, in the parser, the trajectory writer and the reasoning split alike.

**The syntax warning stops crying wolf.** `.h` files were parsed as C, so a correct C++
header with a namespace or a class drew "this edit introduced a syntax error" on the
write that created it: 18 of the 19 warnings in a 90-trial eval run. An ambiguous
header is now judged by whichever of the C and C++ grammars fits it. A corpus of valid
files in some sixty languages (`tests/fixtures/syntaxgate_corpus`) also caught grammars
that reject idiomatic code (CSS nesting, SCSS, Groovy, PowerShell, Tcl, V, assembler),
which are no longer policed; JSON files that are JSONC by convention (`tsconfig.json`,
`.vscode/`) are left alone; a byte-order mark no longer fails the Python check; and the
Python warning names the interpreter it ran under, since chad's may be older than the
project's.

**A slip in how a tool call is filled in no longer costs a step.** Every such slip used to
be answered with a rejection, and the model regenerated the whole call: once, a 990-token
Java file re-emitted because the first attempt had no `path`. Now an `edit` with no `path`
is applied to the one file this turn read or changed that contains `old` (never for
`write`, never to a file the turn did not touch). A hallucinated name like `write_file` or
`str_replace_editor` runs the tool it meant, and a built-in called with another built-in's
parameters runs that tool. The result says so in its first line. A key that is not a
parameter is named in the rejection. Two silent faults in the XML call dialect are gone:
a literal `</parameter>` inside a write's content truncated the file, and a space after
`<parameter=` dropped the parameter. Each new behaviour is a lever (`tool_name_alias`,
`edit_path_inferred`), and a correct call's result is byte-identical. On 30 tasks × 3
the block went 86/90 → 87/90 with zero rejections of these kinds.

**`CHAD_BASH_MAX_CHARS` sets the per-result cap on bash output** before the head/tail
clip (default 20,000, floor 2,000; the full body still spills to disk). At the default
nothing changes. A 6,000 cap was measured on the 11 tasks whose output crossed it: no
pass moved, and it cost 1.47x the wall clock in re-fetch and re-run turns, so the default
stays where it was.

## [2.4.0] — 2026-10-04

The model is unchanged: no re-download.

**Serial decode 11.8 → 12.6 tok/s on the shipped GGUF (+6.7%), drafted 48.1 → 49.6
(+3.0%), bit-identical.** The IQ4_XS, Q4_K and Q5_K decoders in `mlx_gguf.py` read
their quant bytes as aligned 32-bit words instead of one byte load per value: the same
values in the same order, so every output is bit-identical to before, and the GEMV on
the format that carries 38% of the file goes from ~154 to ~180 GB/s on an M4 Pro.
Receipts and the per-format bandwidth map in `benchmarks/gguf_decoders/`.

**A resumed session does not re-read its conversation.** Only the messages used to
survive a session, so `chad -c` prefilled the whole transcript again: at the ~100 tokens a
second the shipped model reads, a 20k-token conversation was three minutes of silence
before the first new token. Quitting the TUI or the REPL now also writes the engine's
cache to `~/.cache/chad/kv` and records where in the session file; `chad -c`, `--resume`
and `/resume` restore it in well under a second (measured bit-identical to the live cache
at 4k, 12k and 24k tokens) and read only what is new. The resumed session keeps the
system prompt it ran under, since the cache was built on it. The files share the warm
prefix's disk budget (`CHAD_KV_CACHE_MAX_GB`); a session that was not quit cleanly, or
one from another model or window, resumes cold as before. `CHAD_NO_KV_RESUME=1` turns it
off.

**A resumed session remembers what the harness knew.** The facts chad gathers for the
result channel — which files the session edited, the outcome of the test command before
its first edit, which files it had already shown a symbol map for — were reset on every
resume, so a resumed session could not say whether a failure predated it and decorated
files the transcript already explained. They are now saved with the conversation and
restored with it.

**Compaction no longer throws the cache away.** On the shipped hybrid model a
compaction used to re-read every token after the first change — in one recorded
session 73,000 tokens re-read to free 20,000, 43% of the wall clock. The engine now
keeps the cached rows of everything that survived the edit, moves them to their new
positions, and reads only the text compaction inserted. The recurrent layers continue
from a state that has just read the same text the edited transcript has at that point.
`CHAD_NO_SCR=1` restores the old behaviour. (Suffix Cache Reuse, Shao et al. 2026, reimplemented for MLX.)

**`/accept` works after the plan is revised.** The handoff was remembered only when the
model wrote the file; a revision is an edit, so the first steer ended in "no plan
pending". Edits now count, `/accept <path>` accepts any plan file, and `/accept` with
nothing pending lists the newest plans. In plan mode a write can no longer replace a
plan file the session did not write.

**The docs describe the chad that ships.** They said chad decodes greedily (it samples at
temperature 1.0), that the turn governor is for one-shot runs only (it applies to every
session), and that conversations are saved only on resume (every one is). Examples are
written as `chad …` and run however chad was installed, the first-run disk requirement
(~30 GB) is stated, and the messages chad prints link to pages that exist.

**`/mcp` shows what you are being asked to trust.** A gated project server was listed
by name only. `/mcp` now shows the command it would run or the URL it would reach, and
`/mcp trust` lists what it trusted, refuses a directory with no `.mcp.json`, and says so
when the trust store cannot be saved. A stored login is tied to the URL it was made
for: a project server that reuses the name of one of yours needs its own login.

**A `!command` in the TUI shows its output.** It went through the renderer for the
model's tool calls: six lines of a success, and only the exit status of a failure. It now
shows up to 200 lines, keeping the head and the tail of anything longer, and a failing
command shows what it printed.

**Quitting mid-turn no longer loses the turn.** ctrl-d and `/exit` closed the app under
the running turn, which was never saved. They now stop the turn, wait for it to save,
and then close. ctrl-c on an empty prompt asks for a second press, text cleared with
ctrl-c goes to the input history, and a `/reset` that has to be deferred keeps your
queued messages.

**Resuming shows what you are resuming.** `chad -c` names the session by its title and
prints the last things you asked, as `/resume` and `--resume` now do. The pickers list
all 20 kept sessions instead of 10, and chad says when saving removes the oldest one.

**Yolo says when its sandbox is not there.** Inside another sandbox (CI, a container
harness, another agent's shell) the yolo sandbox cannot be applied and commands run
unconfined. That was only written to a log that is off by default. Entering yolo now
prints it, as it does when `CHAD_NO_SEATBELT` is set.

**The environment guard says what it withholds.** An interactive session now lists the
credential-shaped variables chad's commands will not see. They used to vanish without a
word: `git push` failed on a missing ssh-agent and `aws` fell back to the default
profile. A command you type yourself with `!` is no longer filtered.

**`/undo` can be undone.** It restored over whatever was in the workspace, including
your own edits since the last checkpoint, without saving it. It now snapshots that
state first and names the checkpoint, says "nothing to undo" when nothing differs, and
reminds you that the model has not been told about the revert.

**MCP and skill problems are shown when they happen.** The first turn of a session
prints one line with how many MCP servers connected, failed or are waiting, and names
the wait while it connects. `/mcp` and `/skills` list every warning, with skipped files
ahead of duplicates; they used to show three. `/mcp login` and `/mcp` run off the UI
thread, so the approval URL appears while the login is still waiting for it.

**Failures at startup say what to do.** A model that fails to load in the TUI now shows
the cause and the fix and the status row stops saying "ready". A `--model` path that does
not exist is reported as a missing path instead of a download problem, and a GGUF chad
cannot read is a message, not a traceback. `--plan --yolo`, `-c --resume`, `--repl` with a
task, and the remote flags without `--backend llama` are errors; each used to be resolved
silently.

**Ctrl-c outside the TUI was a traceback.** In `--repl` and one-shot runs the first
ctrl-c now ends the turn at its next step and the conversation is saved; a second one
quits. Interrupting the first-run download says that re-running resumes it, and an
interrupted `chad prove` still prints the rows it measured.

**`--repl --plan` was not read-only.** The plain REPL never received the start mode, so
`--plan` and `--repl` together ran in normal mode. It now starts in the mode asked for.
A slash command that does not exist (`/hepl`, `/undo 2`, or `/undo` in the REPL, which
only the TUI implements) is reported with a suggestion instead of being sent to the
model as a task.

**A one-shot run reports how it ended.** `chad "task"` exited 0 whether the task landed
or every attempt ran out of budget. It now exits 1 when chad stopped the turn and 130 on
an interrupt. With stdout piped or redirected, only the final answer is written to it
and the trace goes to stderr without colour codes; `NO_COLOR` is honoured.

**chad says which project instructions it read.** A `CLAUDE.md` or `AGENTS.md` longer than
4,000 characters was cut without a word, an empty `CLAUDE.md` hid the `AGENTS.md` beside
it, and `/init` wrote a `CLAUDE.md` that replaced an existing `AGENTS.md`. The session
now names the file, says when it was cut or when a second file is ignored, skips empty
files, and `/init` improves the file the project already has.

**A keystroke meant for a sentence can no longer approve a command.** `y` and `n` answer a
pending approval only on an empty input box, and not in the first 0.4 s the panel is on
screen. `v` prints the complete command or diff: the panel cut bash commands at 400
characters and showed edits as two clipped blobs.

**A mistyped `CHAD_*` number no longer depends on which variable it was.** The
memory-sizing knobs are checked at startup and stop the run with the variable, the value
and the fix. A garbled `CHAD_CTX_SAFETY` used to be swallowed and replaced the RAM
governor with a fixed 120k window. The budget knobs say once on stderr when a value is
ignored, and `chad levers` prints the registry when `CHAD_DISABLE` is wrong.

**The TUI stopped saving after a reset.** `/reset`, `/clear`, `/accept`, `/resume <n>`
and the continue-fresh handoff all replaced the agent with one that never wrote the
session, so `chad -c` resumed the conversation from before the reset. Every agent the TUI
builds now saves.

**A stopped turn says why.** The loop guard and the repetition guard ended a turn without
printing anything: the explanation was returned to callers that discarded it. Both now
print, the other four stops lost their jargon, and the TUI's handoff line says what typing
will do instead of calling every stop a budget.

## [2.3.0] — 2026-09-25

### The ternary default was a mistake; the default is now Unsloth's UD-Q3_K_XL GGUF

**We shipped the wrong weights.** The ternary pack bought a big context window, and the
tasks we tested it on were too easy to show what it cost. On 36 paired polyglot tasks it passes 24 where Unsloth's
[`Qwen3.8-27B-UD-Q3_K_XL.gguf`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) passes
34 (10 up, 0 down, p = 0.002), and the GGUF gets there in 0.30× the generated tokens and
0.38× the wall clock. All twelve ternary failures ran out the 20-minute wall clock.
[Design](docs/design.md#the-weights) has the account; every run cited is in
`benchmarks/polyglot/RUNS.md`.

**chad now reads GGUF files natively.** Converting Unsloth's file to MLX's affine format
passes 6 of 9 trials where the file passes 9: its i-quants have no MLX equivalent. Serving it
from llama.cpp would give up the engine-owned cache. So the llama.cpp blocks load as
they are, and chad's Metal kernels decode them (`gguf_pack.py`, `mlx_gguf.py`; 15
formats, bit-exact to llama.cpp, MIT port credited in `NOTICE`).

- **Re-download: ~14 GB, up from ~8.** The GGUF plus a 1.2 GB sidecar
  ([`nathansutton/Qwen3.8-27B-DFlash2-MLX`](https://huggingface.co/nathansutton/Qwen3.8-27B-DFlash2-MLX))
  with the tokenizer and drafter. Free the old snapshot with `hf cache rm`.
- **Less context: ~74k on 24 GB, down from ~150k.** The median trial peaked at 8.6k.
  `--model` takes any Unsloth file of this model, as a local `.gguf` path or
  `owner/repo/file.gguf`: `UD-IQ3_XXS` (10.9 GB) gets ~138k and passed 8 of 9.
  The ternary and affine packs still load.
- **Serial decode is ~12 tok/s, level with llama.cpp on the same file; drafted, ~46.**
  The affine repacks decoded faster serially (18-21 tok/s) and lost on the tasks. A real
  agent session decodes at a ~21 tok/s median.
- **First start ~75 s, later starts ~9 s.** The first load saves its converted arrays
  to `~/.cache/chad/gguf/` (~13 GB more disk, counted by the preflight).
- **Prefill memory is flat at ~2 GB, down from ~4.15.** A per-chunk OOM snapshot held
  every KV buffer, so each chunk copied the whole cache; on the quantized cache it is
  gone, and prefill attention runs in 64-row slices. Every model gains window (the
  ternary: 172k → 238k). A Metal OOM mid-prefill now re-prefills at half the chunk.

### One benchmark, and no run output in the repository

- **`benchmarks/polyglot` is the one agent eval.** Terminal-Bench (`benchmarks/tb2`), the
  nine-harness grid (`benchmarks/matrix`), the `ctxengine` and search harnesses that no
  longer ran, and two one-off scripts are gone. The grid, with every row it recorded, is
  at the tag `archive/matrix-nine-harnesses` and `benchmarks/matrix/README.md` points
  there; the unmerged SWE-bench kit is at `archive/149-swebench-kit`. The engine
  instruments (`benchmarks/stock`, `spec_decode.py`, `verify_ladder.py`) stay.
- **Run data is published, not committed.** `publish.py` bundles a run with its local
  paths rewritten and uploads only when asked; `fetch.py` brings one back and checks it
  against the sha256 in `benchmarks/polyglot/RUNS.md`. A test fails if run output is ever
  tracked. A model-visible change now arrives with a paired `stats.py compare` a
  contributor can run on their own Mac (CONTRIBUTING.md).
- **Any coding agent can run the polyglot set.** `run.py --harness <name>` drives a CLI
  agent from a data entry in `harnesses.py` — its argv, environment and config files —
  in a throwaway home, with an allowlisted environment, under Seatbelt, outside this
  checkout, at a version pinned in `harnesses.lock`. Nothing reads or overwrites your
  dotfiles. chad in process is one implementation of the same contract, and its rows
  are unchanged.

## [2.2.0] — 2026-09-17

**Model bump: the shipped weights are now Prism ML's ternary build of Qwen3.8-27B.** A
re-download is coming (~8 GB, against ~13); the old snapshot can be freed with `hf cache rm`.
The new default is [`nathansutton/Qwen3.8-27B-Ternary-Bonsai-2-DFlash2-MLX`](https://huggingface.co/nathansutton/Qwen3.8-27B-Ternary-Bonsai-2-DFlash2-MLX):
the same model with every projection Hadamard-rotated and stored at 2 bits (levels
{−s, 0, +s}), repacked text-only with the base tokenizer and the DFlash2 drafter bundled.
7.2 GB resident instead of 12.3, and on a dense model those 5 GB are context: the
governor's window on a 24 GB Mac goes from ~56k tokens to ~150k. Decode holds: 64 tok/s
drafted and 21 serial on the M4 Pro (the 3-bit: ~60 / 18). The cost is quality at the
margin: teacher-forced perplexity on code is 4.49 against the 3-bit's 3.99 (+12%), while all six
private eval tiers tie (56/56, no task flipped either way). The 3-bit quant stays one flag
away: `--model nathansutton/Qwen3.8-27B-UD-Q3_K_XL-DFlash2-MLX`.

What made it run at that speed rather than as a port: the rotated weights need their
transform applied to the activations at runtime, and mlx-lm's plain loader would decode
plausible garbage without raising, so chad routes the pack to its own loader. The decode
fast-path fuses `gate|up`, `qkv|z` and `q|k|v` behind one rotation each and folds the
pack's sign vectors into the weights at install, so a rotation is one kernel in the
activation dtype on every path (serial step, verify forward, prefill) where the pack's own
is four; the small-M verify kernel now covers 2-bit g128 (mlx's stock 2-bit matmul made
an 8-wide verify cost 9× a step and drafting a net loss) and tiles widths 9-24 into 8-row
calls, because the same cliff sat one row past the tile (a 9-token forward: 266 ms → 147;
16 tokens: 343 → 203); the speculative schedule is seeded with the round-cost ladder
measured on these weights instead of the 3-bit's, which prices every width past one 9-18%
too cheap here, and each turn now starts from the ladder the last one measured (not a
measured tok/s change: on low-acceptance text the schedule sits at break-even with
serial on either seed); a checkpoint of the shipped shape with
no bundled drafter borrows the shipped one, so pointing `--model` at the upstream
`prism-ml` pack works too. The pack's chat template defaults `reasoning_effort` to xhigh;
chad passes medium unless `CHAD_REASONING_EFFORT` is set, on every render including the
cross-project warm-prefix head (rendered without it, the head was not a prefix of the
real prompt under the upstream template and every fresh directory paid the cold prefill).
`CHAD_PRISM_ROT_FP32` is the A/B arm for the rotation's precision. A Prism pack the
fast-path cannot fuse now says so, with the reason, instead of decoding several times
slower in silence; sign vectors are shared by content rather than by first-seen-per-width,
which could trigger exactly that; and a donor drafter whose config and weights resolve to
different hub snapshots is healed or refused rather than handed to the loader half-empty.

## [2.1.0] — 2026-09-14

**A write outside your workspace always asks — auto and yolo included.** `write` and
`edit` run in-process, outside the Seatbelt profile that wraps bash, so the modes that
exist to stop asking about edits were waving through a `~/.zshrc`, a `~/.ssh/config`, or
a `.git/hooks/pre-commit` on the promise that an edit's blast radius is a diff in this
repo. A path whose *real* location (symlinks resolved) is outside the working directory,
or under `.git/hooks`, now goes to the confirm prompt in every mode, and the preview
names where the write actually lands rather than the path as written. It escalates, it
never hard-denies: writing to `~/.chad`, a temp dir or a sibling repo is a legitimate
request, just not one to apply unseen — but a headless run, with nobody to ask, blocks it
and tells the model why. In the same pass the bash environment guard picked up the
credential carriers its suffix list missed: `SSH_AUTH_SOCK` (your live agent socket),
`DATABASE_URL` and `…_DSN`, a bare `…_KEY`, `…_PAT`, `…_AUTH`, `…_TOKEN_FILE`,
`AWS_PROFILE`, and any `…_URL` whose value carries a `user:pass@` (`CHAD_NO_ENV_GUARD`
is still the escape hatch).

**`chad serve` is gone, and the cache quarantine with it.** chad runs the model in-process
on MLX or as a client of a llama.cpp server; nothing drove chad as a *backend*, so the HTTP
server, its `serve` subcommand, and its `/warm` and `/cache` endpoints are deleted rather
than hardened. The remote client stops probing a server for those extensions: against any
llama-server the warm-prefix checkpoint is simply skipped, because the KV cache lives in
the server process where chad cannot reach it. `Engine.push_cache`/`pop_cache` and the
spill checkpoints they wrote go with it — their last caller left in 2.0.0. Warm-prefix
checkpoint filenames are unchanged, so an existing on-disk warm start still hits.

**mlx 0.32.2 is admitted.** The exact `mlx==0.32.0` pin from 2.0.1 kept 0.32.1 out and
every later point release with it. 0.32.2 is now re-gated on the shipped model by the
pin comment's own rule — greedy output byte-identical to 0.32.0 on both a no-think prompt
and a thinking turn with the drafter on, decode within noise — so the dependency becomes
`>=0.32.0,!=0.32.1,<=0.32.2`: exactly the releases that have been checked. An open upper
bound would admit the next release ungated, which is how 0.32.1 reached `uvx chad-code`
users in the first place.

**Saved sessions no longer keep your secrets.** A resumable transcript stored every tool
argument and result verbatim, so one `cat .env` left a token on disk and replayed it into
the model on the next `-c`. Known-prefix secrets (bearer tokens, `sk-`/`ghp_`/`xox` keys,
`aws_secret_access_key`, `api_key`) are masked before the file is written; the in-memory
transcript is untouched, and bare high-entropy blobs are left alone so a git sha survives
a resume. The edit-checkpoint shadow repos get the same treatment: mode `0700`, secret-
shaped files excluded (and untracked if an older shadow already committed one), and any
shadow with no snapshot for 30 days swept once per process.

**Plan mode cannot be walked out of through a symlink.** The read-only promise is one
tested function now instead of an inline condition the tests re-implemented, and the write
gate resolves the target's symlinks against the real working directory — so a `plans`
entry that is itself a link, which a cloned repo can ship, no longer carries an
unconfirmed plan-mode write wherever it points.

**A salvaged tool call runs what the model actually wrote.** When a `<tool_call>` body
does not parse, chad retries after repairing trailing commas, Python constants and bare
keys. Those repairs ran over the whole call text, string values included, so a rescued
`bash` could run `assert x is null` where the model wrote `assert x is None`, and a
rescued `write` could put `true` into the file — with a tool result that looked like a
normal run. The repairs now apply only *between* string literals; a call that parsed only
because the inside of a string was rewritten falls through to the malformed-call nudge.

**A turn that raises no longer corrupts the ones after it.** The engine keeps a ledger of
which token ids are resident in the KV cache, and because the shipped hybrid cache cannot
be trimmed, the next turn trusts it: a cache holding tokens the ledger does not know about
means every later turn prefills on top of them, with no error anywhere. Any exception once
a prefill has started now drops the cache, which is the only truthful ledger; the
speculative loops keep theirs only when every attention layer's offset still matches its
length. The TUI keeps the same engine alive after a turn error, so one exception used to
be enough. Warm-prefix checkpoints also key on the effective context length now (above the
native window the model loads with a rope override, so the same ids cached under it are a
different cache) — existing checkpoints miss once and are rebuilt.

**Three guardrails now behave the way they were described.** A bash command that cleanly
reverts the working tree (`git checkout -- .`, `git reset --hard`, `git stash`) un-sets the
made-an-edit flags, so the empty-diff gate re-arms instead of accepting `done` on a clean
tree. Only a command that *executes* code clears the unverified-edit flag — `sed … | cat -A`
no longer counts as verification — while the everyday shapes of a real test run
(`VAR=value` prefixes, `timeout`, a path-qualified `.venv/bin/python`, `coverage run`) do,
so a model that did run its tests is not sent back to run them again. And a call batched
alongside `done` now runs, through the ordinary validate/gate/confirm/dispatch path,
before the done-gates judge the turn; it used to be dropped on the floor.

**Starting chad is quicker, and an idle prompt stops working.** `--help`, `--version` and
`chad levers` imported the inference engine, and with it mlx_lm and transformers, before
argparse even ran; the CLI binds those on first use and `chad --help` drops from ~0.9 s to
0.05 s. Loading a model under a context override no longer loads every weight twice (the
logits are bit-identical either way). And the TUI refresher, which redrew twenty times a
second for the life of the process, now redraws an idle prompt only when something it
shows has changed — a running turn and an open mic still tick.

**Bounded caches instead of unbounded ones.** On an empty `bash` grep the definition
pointer parsed every code file in the repo, synchronously, and could re-walk the tree on
every later miss; it is memoized per identifier and gives up after one second. The
repo-map disk cache was never evicted and unpickled a stale file in full before checking
its version — a cache file now opens with a JSON header that is checked before the body is
read, stale files are deleted, and the first save in a process sweeps the directory: files
idle for 30 days first, then the oldest until it is under 256 MB.

**`chad-bench` measures the configuration you asked it for.** Both benchmarks built the
engine directly and left the KV-cache width at its dataclass default, so `CHAD_KV_BITS`
was ignored and an A/B against the shipped default came back as a clean null — not an
error, a wash. Both call sites share one constructor now, and the report echoes the cache
width and the measured bytes per token, which is the one number that cannot lie about
which cache got built. Separately, a DFlash2 sidecar is loaded at the width it was *built*
at rather than the caller's default: an 8-bit sidecar used to fail its shape check and be
dropped by the catch-all, leaving the run decoding with no drafter and nothing saying so.

**Not user-visible**: one `make gate` target that CONTRIBUTING, RELEASING and CI all run;
`uv run pytest -q` is model-free by default (`CHAD_MODEL_TESTS=1` opts into the tier that
downloads a proxy model); mypy is green on Apple Silicon and runs there in CI; a
plain-language pass over the README and docs; a llama.cpp DFlash2 arm and three more
measured nights in `benchmarks/`; and new tests for the CLI mode matrix, the `run_turn`
exit branches and per-test session isolation. Since then: anti-slop runs as the gate's
fourth lane; every CI action is pinned to a commit, Dependabot skips mlx patch bumps, and
Python 3.14 joins the test matrix; and `AGENTS.md` carries a routing table and a
per-module architecture map.

**Six small correctness fixes**, independent of each other and each user-visible:

- **A new session starts with an empty plan.** The todo list is module state that
  outlives a turn by design, so `/reset`, `/accept`, `/resume` and every fresh agent
  inherited the previous session's leftovers — the pinned panel kept showing a dead
  plan, and the `done` guardrail questioned the first turn about someone else's open
  items.
- **The file tools read and write UTF-8 instead of the locale encoding.** Where no
  locale is set (the documented `--backend llama` container path) `edit` raised a
  decode error on any file with a non-ASCII character in it. A file that genuinely is
  not UTF-8 now gets a clear refusal rather than a rewrite that would persist a
  replacement character over every odd byte.
- **Long bash output in the narrow band just under the cap is no longer "truncated".**
  A body pushed over the budget by its own clip note took the truncation path, where
  the omitted-character count came out negative and the head and tail slices
  overlapped — the middle printed twice, under a notice saying it had been dropped.
- **A legacy single-slot session file is removed only once it has been copied.** A
  failed write used to delete the only copy of that conversation; a file that will not
  parse is now renamed aside instead of deleted.
- **`chad prove` always prints its scorecard.** A check script that hangs is a failed
  task and a task that raises is a failed row, instead of a traceback in place of the
  scorecard and `results.json`.
- **Trajectory timestamps follow their message.** They were carried across rebuilds by
  position, so after the first compaction every surviving step reported an earlier
  message's time.

**`CHAD_NO_SKILLS=0` now disables skills**, like every other `CHAD_NO_*=0`. It was the
one switch parsed by value rather than by presence: `CHAD_NO_SEATBELT=0` turns the
seatbelt off, but `CHAD_NO_SKILLS=0` left skill discovery on. These flags read as set or
unset, so unset the variable — don't set it to `0` — to keep skills.

**Upgrading costs one cold prefill.** The `write_todos` line in the system prompt now
describes the JSON list the tool actually accepts; it had advertised a markdown
checklist the tool rejects, so a model that followed its prompt burned a step on a
rejected call. Changing the prompt changes the stable prefix every warm-start
checkpoint is keyed on, so the first run after upgrading re-prefills it once.

**`CHAD_SESSION_DIR` relocates saved sessions**, the way `CHAD_CHECKPOINT_DIR` already
relocates edit checkpoints: an eval or test suite can keep `--continue`/`--resume` state
out of `~/.chad/sessions`. Unset, nothing changes.

## [2.0.3] — 2026-09-08

**Fix: the on-disk warm start now hits in every directory.** The system-prompt KV
checkpoint was keyed on the whole rendered prompt — working directory, workspace listing
and project docs included — so only a restart in the *same* project could hit it, and a
fresh directory paid the full ~2.5k-token cold prefill every time. `benchmarks/matrix`
caught it: 32 of 32 fresh-directory cells missed, 24.1 s each, which is the same
volatile-string-in-the-cached-prefix bug the grid found in goose 1.39. The engine now
keeps two checkpoints: the full prefix (same project → zero prefill, as before) and its
static head — the tool schemas and behavioral prompt, byte-identical in every project —
which any directory restores before prefilling only its own few-hundred-token tail. The
banner and the prefill trace report the new outcome as `partial`; `chad serve` accepts
the head on `/warm`; the divergence rebuild falls back to the head when the full
checkpoint has been evicted. `benchmarks/matrix/run.py smoke` now runs the in-process
arm twice in fresh directories and drops it if the second one misses.

## [2.0.2] — 2026-08-27

**Fix: a stray `<think>` no longer discards the turn it appears in.** A thinking turn is
stored so that re-rendering it extends the live KV cache instead of re-prefilling the
transcript. Two helpers held that invariant, and both assumed at most one, well-formed
think block — so a model that wrote `<think>` *inside* its own reasoning defeated both at
once: the block was never closed, the turn was stored raw and re-rendered with an
injected empty block (diverging from the cache at the turn's first token), and the
reasoning before the stray tag was dropped from the transcript entirely.

Now only the closing tag decides whether a block is open, and only a *leading* `<think>`
is treated as a delimiter — any later tag is reasoning the model wrote, not structure.
Measured on the Qwen3.8 template, a stray-tag turn re-prefilled 1146 tokens before the
fix and 22 after, with the dropped reasoning restored.

## [2.0.1] — 2026-08-23

**Hotfix: pin mlx to 0.32.0.** mlx 0.32.1 (released after 2.0.0) produces degenerate
generations with chad's kernel stack — garbage reasoning blocks, repetition loops, and
hallucinated tasks from the first token. A fresh `uvx chad-code` resolved 0.32.1 and got
the broken behavior; the same wheel forced to `mlx==0.32.0` behaves normally (A/B on the
same prompt and repo). Until the point release is re-gated against chad's QSDPA/DFlash2
kernels, the dependency is an exact `mlx==0.32.0` pin. No harness or model changes.
(Superseded: the pin now admits later point releases once they have been re-gated — the
current range is in `pyproject.toml`.)

If you installed while 2.0.0 was current and saw garbled output, upgrade
(`uvx chad-code@latest` or `pip install -U chad-code`) — nothing else is needed.

## [2.0.0] — 2026-08-23

**The lean release, a new brain, and a faster one.** chad 2.0.0 is the drastic
simplification the 1.x measurement program earned: every lever pack, alternate tool
dialect, and scaffolding layer was measured against the bare model + tool loop with
pre-registered paired contrasts, and nothing beat it. What survives is the bare loop plus
the result-channel levers that make the bash route honest — now the default, all ON. Around
that smaller harness the release changes the model chad runs (Qwen3.8-27B, dense, 3-bit)
and lands a block-speculative decoder that roughly triples single-stream decode.

**Two breaking changes to read before upgrading**: the default model is different (a fresh
~13 GB download; the old weights can be deleted), and chad no longer supports Macs below
24 GB.

### The docs say what chad is, and quote nothing it can't reproduce on a Mac

- **No benchmark scores, no comparisons to other agents or hosted models.** 1.x quoted a
  Terminal-Bench 2.1 pass-rate and charted it against the paid leaderboard. Both are gone
  from every page, and the release checklist now forbids them: the number was measured
  with the weights served from another machine into Linux containers, which is not the
  system chad is — a 24 GB laptop with the model in-process. The containerised harness
  stays in `benchmarks/tb2/` as maintainer tooling for *paired* A/B runs, with no
  published number.
- **What replaces it is a stock-engine comparison on the same weights and the same Mac**
  (`benchmarks/stock/`): llama.cpp and Ollama on Unsloth's `UD-Q3_K_XL` GGUF against chad
  serial and chad default, each measured with its own benchmark. Serial decode lands in
  the same place on every engine — the bandwidth wall — and the DFlash2 drafter is the
  gap. The README leads with that table.
- **The README is rewritten around the two things chad is for**: a Claude-Code-shaped
  developer experience for one scoped task at a time, and a 24 GB MacBook Pro as the whole
  machine. The engineering budget went to tokens per second and to context frugality;
  everything else is deliberately plain. The "harness beats the model" framing of 1.x is
  retired — the model got good, and the harness's job is to make it accessible.


### `write_todos` takes a checklist

The planning tool's wire format is now a markdown checklist — one item per line, the same
text the tool prints back — instead of a list of `{content, status}` objects:

```
[x] a step that is finished
[~] the step you are working on now
[ ] a step still to do
```

Updating the plan is now copying your own last output forward and flipping a box, which
is what a model writes unprompted. The nested-object form it does not: across a 44-task
benchmark screen, **every one of 96 `write_todos` calls arrived mis-shaped** — the array
double-encoded as a JSON string — and only landed because the validator's repair stage
un-stringified each one. The tool worked, but entirely on the strength of a repair path,
and the `CHAD_NO_VALIDATE` baseline had no such path.

- The structured list is still accepted, as is either form double-encoded as a string, a
  list of bare lines, markdown bullets, `1.` numbering, and word marks (`[done]`, `[wip]`).
  Nothing that already worked stops working.
- Unparseable input returns a message that shows the format, instead of a silent no-op plan.
- The schema declares the shapes with `anyOf`, which the validator now understands: it
  takes the first branch that validates cleanly, and on total failure reports the branch
  that came closest, so a bad `status` still names the field and the enum rather than
  degrading to "expected string".

### A final plan update paired with `done` is no longer dropped

A `write_todos` and a `done` emitted in the same step — the model's habitual closing move —
lost the plan update: the terminal-tool short-circuit returned before the execute loop, so
the step where every item gets marked `[x]` was discarded and the recorded plan ended each
turn a step stale. The update now runs before the turn ends. It touches no files and counts
as no work, so the verify-before-done gates are unaffected; on the paths where `done` is
rejected and the turn continues, the model now sees its own plan instead of a hole.


### DFlash2 block speculation replaces the MTP head

*(The MTP self-speculative decoder described under [Decode speed](#decode-speed) below was built and measured inside this same release cycle and never shipped; DFlash2 superseded it before the tag.)*

Decoding on the shipped model speculates with a **DFlash2 block drafter**, and the
checkpoint's multi-token-prediction head is **gone** — head, sidecar loader, draft-schedule
knobs and shortlist readout, ~900 lines and eight environment variables. The drafter (1.9B,
converted from the DFlash2 release for this model) reads the main model's residual stream at
five tapped layers and proposes a whole block of tokens in **one** forward, where the MTP
head had to chain one step per token and its acceptance decayed past depth 3. It measured
faster in every mode, so keeping a second, slower drafter alive only bought a fallback that
nothing preferred.

- Measured on an M4 Pro, shipped 3-bit quant, one load, same prompts, 384-token decodes,
  medians: greedy serial 17.5 → **60.1 tok/s** (3.4×, MTP was 26.1); at the thinking
  sampling preset 22.4 → **49–51** (MTP 22.4); non-thinking 23.7 → **52–54**; code 24 → 44.
  (Before the matmul kernel below: 28.1 / 27.3 at width 4, the ladder's optimum; with its
  first version 47.7 / 41.4.)
- **The drafter ships inside the model repo**, pre-quantized, as `dflash/`. There is no
  second download, no consent prompt, no 3.8 GB bf16 fetch and no local quantize step on
  first run — one repo, ~13.2 GB, and the speculative decoder is simply there. Weights
  outside a bundle still load via `CHAD_DFLASH_PATH`, and
  `python -m chad.mlx_dflash <dir> --out <model_dir>/dflash` builds a bundle for another
  target.
- Verification, rollback and the exact-acceptance rule are unchanged: every emitted token
  is the target's own choice for its position and sampled output keeps the true
  distribution. Greedy output is identical to plain decoding *to kernel rounding*: the
  batched verify forward and the serial step run different matmul/attention kernels, so a
  greedy run follows serial until the first near-tie and can branch there (measured: 4/10
  160-token generations bit-identical, the rest diverging 10–95 tokens in, with or without
  the matmul kernel below and with or without cache reuse). The earlier "token-identical"
  claim was a short run that never met a near-tie.
- The drafter always proposes its full block of 7; a per-round schedule decides how many
  of those proposals to verify, narrowing or skipping a round when recent acceptance drops.
  It is the default on the **floor**: a full-block round costs ~2.2 serial steps whatever it
  commits, so a fixed block on low-acceptance text measured *below* serial (11.7 tok/s
  against 15.2 at the thinking preset; 17.5 against a 21.4 schedule on a real session
  context), where the schedule never went under serial. `CHAD_DFLASH_ADAPTIVE=0` verifies
  the full block every round (~12% faster at the greedy median, a tie at the thinking
  preset); `CHAD_DFLASH_DRAFT=N` caps the width. `CHAD_NO_DFLASH=1` now decodes serially
  rather than falling back to a second drafter.
- `benchmarks/spec_decode.py` measures serial, schedule and fixed-block arms in one load,
  on windows of this repo's own docs and code and on real mid-session contexts replayed
  out of `~/.chad/sessions` (12–19k tokens, tool results and schemas in place), and reports
  median and floor per arm plus acceptance by what the model was writing. On real contexts:
  greedy serial 14.8 → 31.7 tok/s (schedule) / 36.0 (fixed block); thinking preset 13.9 →
  27.6 / 27.1. The drafter accepts 35–55% of drafted positions inside `<think>` and
  70–90% on tool calls; the 60 / 49–51 figures above are memorized-prose seeds at ~95%.
- Memory: +1.1 GB resident for the drafter (its context cache is a 2048-row ring, ~40 MB);
  on a 24 GB box that is ~30k tokens of context ceiling.
- **Removed:** `CHAD_NO_MTP`, `CHAD_MTP_ADAPTIVE`, `CHAD_MTP_DRAFT`, `CHAD_MTP_MAX_DRAFT`,
  `CHAD_MTP_H`, `CHAD_MTP_PATH`, `CHAD_NO_DRAFT_SHORTLIST`, `CHAD_DFLASH_REPO`, and
  `python -m chad.mlx_mtp`.

### Small-M matmul kernel for speculative verify

Verifying a draft of k tokens is a k+1-row forward, and stock `quantized_matmul` priced
every extra row at ~33 ms on the shipped model — the ladder that pinned the block drafter's
width at 4. `mlx_qmm_mma.py` is a small-M MMA kernel in the lineage of avlp12's `qmm_mma4`
(via mlx-dspark, MIT): one 8×8 `simdgroup_matrix` tile covers every verify width, so each
weight group is read once for all rows. Its loop is rebuilt around the fragment registers —
both operands are written straight into the MMA fragments (no threadgroup staging, no
barriers in the K loop), the product runs transposed so each lane's weights are sixteen
contiguous values of one row, weights enter the MMA as the exact bf16 of `2^bits + v` built
by a bit-insert with the affine scale and bias folded in once per group, and rows past M are
zero-filled in-kernel (no padded copy of the activations). It serves 3/4/5/6/8-bit g64
weights, so the 3-bit body and the 5-bit `lm_head` qualify. A load-time probe races it
against the stock kernel per weight shape and per width on the running machine, keeps only
the winners (cached), and everything else stays stock. On the shipped model every eligible
shape wins from five rows up (3-bit MLP 1.3× at five rows, 2.1× at eight; the 5-bit
`lm_head` 1.4× / 2.3×; the kernel is flat in M), which makes a full-block verify round cost
2.2 serial steps instead of 3.2 — greedy 47.7 → 60.1 tok/s, thinking preset 41.4 → 49–51.
The chip's MMA issue rate (~5.4 TFLOPS, measured) is now the wall: at eight rows the
MMA alone costs what the weight stream costs. `CHAD_NO_QMM_MMA=1` is the A/B arm;
`CHAD_QMM_MMA_RECAL=1` re-probes after an mlx upgrade.

### A clip is a loan, not a deletion

chad truncates tool output in three places — bash's own head/tail budget, the per-result
backstop cap, and compaction's aging passes. Only the first one used to keep the bytes it
dropped. Measured over the banked session archive: of the results compaction trimmed,
**7.6% were later re-fetched with a byte-identical call** (17 of 225, across 7 sessions) —
a dead turn plus a full re-prefill each, on a box where a turn is 30–60 s. The clips that
already carried a pointer were re-run **0** times.

- **Compaction's trims now carry an executable pointer** (`trim_spill`). Before a tool
  result is head/tail-trimmed, the full original goes to a spill file and the trimmed
  message names it, so the omitted middle costs a `grep` instead of a repeat of the call.
- **The per-result backstop cap joins the same contract** (`result_spill`), and now keeps
  a **tail** as well as a head — a head-only clip of a long error kept the preamble and
  dropped the sentence that said what went wrong.
- **One spill store, one budget.** `spill.py` holds the file/permission/retention
  discipline all three call sites share: per-process session dirs, per-kind file counts, a
  dir-wide byte cap, 0600, and a 7-day sweep of dirs orphaned by dead processes. A body
  that is already spilled re-points at its file rather than being written twice.

### Fixed

- **An MLX deprecation warning printed into the TUI during model load** (`mx.metal.device_info`
  → `mx.device_info`), garbling whatever was being typed ahead. The kernel-probe cache key it
  fed is unchanged.
- **`/compact` raised `AttributeError`** the moment a session had an untrimmed tool
  result: the manual reclaim path filtered on a module constant that no module defines.
  It had no test, which is how it shipped; it has one now.

### Added

- **`/ctx`** — where the context window actually went, in tokens of the model's own
  tokenizer: system prompt, tool schemas, history, and inside history the think residue,
  the tool results, and the last step's results. `context N` says how full the window is
  and nothing about why; a 40k skill body, an eager MCP server's schemas and a transcript
  of think blocks all read identically on the bare gauge. Read-only and model-free, so it
  works mid-turn — which is when the question gets asked.

### Skills are slash commands now

- **The skill catalog is out of the system prompt.** Agent Skills used to ride in every
  prompt as an `<available_skills>` catalog so the model could select one, and be loaded
  through an `activate_skill` tool. Both are gone. Every installed skill is now a slash
  command: type `/` to see them all in the completion menu, `/ship` to run one,
  `/investigate the flaky test` to run one against a specific ask.
- **The measurement:** against 62 installed skills the catalog cost **4,751 tokens** and
  the tool's enum another 294 — together 65% of the entire system prompt, on every turn of
  every session. The system prompt went **7,975 → 2,824 tokens**. On a 24 GB Mac, where
  the usable window is ~50k, that is 10% of the window handed back, and it no longer grows
  with the number of skills you have installed.
- **A loaded skill is a user turn**, not a tool result and not a prompt block — scoped to
  the task, reclaimable by compaction once it is done (though still protected while the
  task is live: you asked for that guidance by name).
- **The load prints its price.** `loaded skill ship (41,238 tokens)` — big skills are big,
  and on this hardware you should see that when you spend it, not infer it later from a
  surprise compaction.
- This is a deliberate divergence from the Agent Skills spec's tier-1 disclosure. chad
  reads the same `SKILL.md` format from the same directories; it just declines to spend
  60% of a small model's prompt letting it guess at a choice you can make from a menu.

### The purge

- **One tool surface.** The model sees exactly `bash`, `edit`, `write`,
  `write_todos`, and `done` (plus MCP tools where configured).
  Removed wholesale: the dedicated `read`/`grep`/`glob` tools, the line-addressed
  edit family (`replace_lines`/`insert_lines`), the tree-sitter symbolic tools
  (`repo_map`/`overview`/`view_symbol`/`find_symbol`/`definition`/`find_refs`/
  `hover`/`replace_symbol`/`insert_symbol`/`rename_symbol`), the LSP client, and the
  `task` sub-agent system. The former `CHAD_LEAN` arm is simply what chad is now.
- **Eight levers, all ON.** `env_manifest`, `bash_read_skeleton`,
  `bash_empty_diagnose`, `bash_trim_keep_failures`, `verify_baseline`,
  `bash_line_clip`, `edit_miss_diagnose`, `rg_replace_flag_note`. `CHAD_DISABLE=a,b`
  (or `all`) switches them off for leave-one-out ablation; `CHAD_ENABLE` is gone.
  The other ~48 registered levers of 1.x — none of which earned a positive
  pre-registered contrast — were removed along with their machinery.
- **Safety is no longer optional.** The macOS Seatbelt sandbox for yolo-mode bash,
  shadow-git edit checkpoints (`/undo`, `/restore`), the scoped destructive-command
  guard, and credential-shaped env filtering for bash children are all unconditional
  now (escape hatches: `CHAD_NO_SEATBELT`, `CHAD_NO_ENV_GUARD`,
  `CHAD_NO_DESTRUCTIVE_GUARD`; opt-in tier: `CHAD_PROTECT_GIT`).
- **Syntax gate is warn-only.** A mutation that introduces a parse error lands and
  carries the warning in the same tool result; the lever-gated reject/revert tiers
  are gone.
- **Removed A/B knobs**: `CHAD_ENABLE`, `CHAD_LEAN`, `CHAD_NO_SYMBOLS`,
  `CHAD_NO_TASK`, `CHAD_HIDE_TOOLS`, `CHAD_PROFILE` (model profiles are gone; the
  prompt is model-agnostic), `CHAD_OFFLOAD_DIR`, `CHAD_LSP_TIMEOUT`,
  `CHAD_LSP_INIT_TIMEOUT`, `CHAD_LSP_DIAG_TIMEOUT`, `CHAD_LSP_MAX_RSS_MB`.
  `CHAD_THINK_CEILING` now defaults to 0 (off).
- **Dependency drop**: `rustworkx` (the repo-map PageRank is gone; tree-sitter tags
  stay, powering the ambient skeleton/definition-pointer lever).

### Breaking: one model, and it is a different one

- **The default model is now [`Qwen3.8-27B UD-Q3_K_XL-DFlash2`][model]**, a dense `qwen3_5`
  hybrid (64 layers: 48 GatedDeltaNet + 16 full attention) quantized to 3-bit group-64
  with `lm_head` held at 5-bit, plus the bundled DFlash2 drafter. ~13 GB resident, 262k native context. **This is a fresh
  download on first run after upgrading**, and the Ornith weights in your Hugging Face
  cache can be deleted once you are happy (`hf cache` will find them).
- **The Ornith 35B/9B pair is retired**, and with it the RAM-aware pick that chose between
  them and the `--model 35b` / `--model 9b` / `--model 27b` shorthands. `--model` now takes
  `auto` or a repo id / local dir, nothing else — a stale `--model 9b` in a script is now a
  literal (nonexistent) repo id rather than a silent alias, which is deliberate: a
  half-removed alias table would quietly load the default and never tell you.
- **Breaking: 24 GB is the floor.** There is no smaller model to fall back to, so a Mac
  below the target gets a one-line warning at startup and runs anyway — chad advises, it
  does not gate — but ~12 GB of weights plus the ~4.3 GB prefill transient leave too little
  for a usable KV cache. Even at 24 GB the honest window is ~56k of the model's 262k; the
  banner has always stated what you actually got.
- **Why these bits.** On a dense model every parameter is on the critical path for every
  token: no expert redundancy to absorb quantization error, and shrinking the weights is
  the only decode lever there is. The recipe follows what the calibrated GGUF builds of
  this checkpoint agree on — `lm_head` is a second full 1.27B-param tensor (vocab 248,320,
  untied) and is where protection pays, while `embed_tokens` is a lookup table whose
  per-row error never compounds through a matmul and is the cheapest tier to cut. Holding
  both high, as a uniform "sensitive tier" would, spends ~0.78 GB on the tier that needs it
  least — and on a 24 GB box 1 GB of weights is ~16k tokens of context.
- **It ships its trained MTP head** as `mtp.safetensors` alongside the weights, which is
  what the new self-speculative decoder drafts with (below). The conversion is ours rather
  than mlx-community's: identical language weights, minus the 0.86 GB BF16 vision tower
  that mlx-lm's loader discards at load anyway, plus that head.
- **`chad prove` now runs the shipped model** instead of pinning a smaller stand-in. It
  answers "does what I am about to run work on this machine", which a stand-in cannot, and
  it costs no extra download since these are the weights chad was going to fetch anyway.
[model]: https://huggingface.co/nathansutton/Qwen3.8-27B-UD-Q3_K_XL-DFlash2-MLX

### Decode speed

- **MTP self-speculative decoding** (`mlx_mtp.py`, default ON where a head exists).
  Drafts with the checkpoint's own trained multi-token-prediction head loaded as a
  sidecar, verifies in one batched forward, and applies exact rejection sampling — so
  greedy output stays token-identical to the non-speculative path and sampled output
  keeps the model's true distribution at any temperature. The shipped model bundles a
  head, so this is on by default; a checkpoint without one is unaffected.
  Measured on an M4 Pro at temp 1.0: 1.38× on quote-heavy spans, 1.11× on novel code,
  1.0× on free prose. `CHAD_NO_MTP=1` disables it.
- **Adaptive draft depth.** Rather than a fixed draft width, a per-round cost model
  picks the depth from recent acceptance, and a full-accept streak qualifies a jump
  onto the measured flat verify-cost plateau (S≥10 verifies cost about the same
  through S=32). Low-acceptance regimes — temp-1 thinking, cold content — collapse to
  depth 1–2 or a free skip, so the schedule degrades to fixed-k behavior rather than
  below it. `CHAD_MTP_ADAPTIVE=0` restores fixed width; `CHAD_MTP_DRAFT` forces one
  (and implies adaptive off); `CHAD_MTP_MAX_DRAFT` lowers the depth cap from its
  default of 31 and `CHAD_MTP_H` seeds the cost model.
- **An S>1 tier for the fused quantized-KV attention kernel** (`mlx_qsdpa.py`).
  Speculative verification dispatches multi-token attention steps, which otherwise
  fall back to dequantizing the whole cache once per attention layer. The fused
  wide path now serves every verify width the draft schedule can pick, up to 24;
  above that the fallback keeps them, because its cost is flat in width while the
  fused kernel's partials slab is not, so the two cross over just under 32.
  Measured on the shipped model as verify-round time (one load, interleaved arms,
  real forwards): **+8.6% at 8k, +19.8% at 20k, +36.4% at 40k** for a width-10
  round — the first rung of the plateau, and the one the schedule reaches most —
  tapering to +2.2/+6.8/+12.3% at width 24. The gain grows with context because
  the fallback re-reads the whole cache and this kernel reads it packed. Widths
  the fused path never serves are unchanged within ±0.5%. Numerics stay at
  output-dtype rounding level against an fp32 reference, the same acceptance class
  as the fallback — though, like any two kernels for the same math, not bit-identical
  to it, so flipping the knob can move a greedy near-tie.
  `CHAD_NO_QSDPA_WIDE` / `CHAD_NO_QSDPA_WIDE_SGM` disable the tiers,
  `CHAD_QSDPA_WIDE_KERNEL` forces the single-kernel variant.
- **Verify-width kernel warming.** The attention kernel is templated on the verify
  width, so a width that has never run is a Metal compile on the critical path of a
  real step. Load now warms exactly the widths *this* configuration can dispatch —
  the ones the draft schedule can pick, intersected with the ones the fused kernel
  serves rather than the dequantize fallback — not the union of everything.
  `CHAD_NO_KERNEL_WARM=1` opts out.
- **Wide prompt-lookup decoding is now opt-in** (`CHAD_USE_PLD=1`), not default.
  PLD drafts from context recurrence, so it can only accelerate text that already
  appeared — and on real agentic traces that is a minority of what this agent
  generates (~62–66% of generated tokens are `<think>`, and reasoning prose replays
  at ~2.3%). Whole-session contribution measured at +2.2% of generated tokens. It
  does not compose with MTP (one generate loop each), so on a checkpoint that
  self-speculates, MTP is the better of the two.
- **CATS sparse decode removed.** It never beat the alternatives on the hybrid and
  could not run alongside speculation.
- **`CHAD_NO_DRAFT_SHORTLIST=1`** disables the 2-bit shortlist readout used by the
  greedy draft chain (draft-side only, never load-bearing — the chained drafts'
  full-vocab `lm_head` read was ~70% of the head-step cost).
- **Dead kernels removed.** Three custom decode paths earned their keep on a model or an
  mlx version chad no longer ships against. Rather than linger as knobs that do nothing,
  they are gone:
  - `mlx_moe_fused.py` (the fused sparse-MoE decode kernels) and the MoE branch of
    `mlx_fastpath.py`. The shipped model is dense; `install()` now declines a MoE
    checkpoint outright instead of half-applying the dense transforms to it. **Removed
    knob: `CHAD_NO_MOE_FUSED`.**
  - The S=1 `simdgroup_matrix` attention tier in `mlx_qsdpa.py`, which needed exactly 8
    query heads per KV head to fill its fixed 8×8 score tile. The shipped model is GQA-6
    and could never dispatch it. **Removed knob: `CHAD_NO_QSDPA_SGM`.** Its *wide* (S>1)
    sibling carries the retile idea forward on virtual rows and has no such constraint —
    that one is live and is what speculative verification runs on.
  - `mlx_qmm_s.py`, the fused small-batch quantized matmul, and the `QMM` indirection
    in `mlx_fastpath.py` that existed only to host it. Re-measured against the stock op
    at bf16 — the dtype the model actually runs, and the one an earlier fp16-only
    measurement got wrong — on real verify shapes with cold weights, it is 1.01× at
    S=3 (the shipped speculation width) and 0.71× at S=6: par at best, slower where it
    matters. A kernel that ships OFF because it loses to the op it replaces is dead
    code, not scaffolding. **Removed knobs: `CHAD_QMMS`, `CHAD_NO_QMMS`.**

### Context, sampling, and other changes

- **Breaking: `CHAD_CTX_RESERVE_GB` is replaced by `CHAD_CTX_SAFETY`.** The headroom
  lever is now a *fraction* of the live Metal budget the auto-sizing may spend
  (default 0.975) rather than an absolute gigabyte reserve, which is what lets the
  same setting mean the same thing on a 16 GB and a 64 GB machine. The compaction
  threshold now also subtracts the **prefill transient** — the attention scratch live
  at the same moment as the cache — which is fixed rather than per-token (measured on
  the 27B: 1.8 GB at 8k, 4.15 GB at 49k, flat thereafter). `CHAD_CTX_LIMIT` still
  forces an exact threshold.
- **New sampler knobs**: `CHAD_TOP_K` (quant-tail trim, off by default) and
  `CHAD_PRESENCE_PENALTY` (0.0 by default and worth leaving there — code is
  inherently repetitive, and measured at 1.5 the model produced 45 steps of pure
  exploration, zero edits, and visibly corrupted tool arguments). All five sampler
  settings now travel as one call, so `chad serve` honors them too — previously a
  server started with `CHAD_MIN_P` ran without it and said nothing.
- **New: `CHAD_REASONING_EFFORT`** (`xhigh` | `medium` | `low`) sets the
  template-level reasoning budget on checkpoints whose chat template accepts one.
  Unset, the argument is not passed at all, so templates without the knob are
  unaffected.
- **Tab-indented files edit correctly.** The `edit` tool's indentation-drift recovery
  mis-indented a majority of edits in tab-indented sources; over the dogfood corpus
  that path went from 33% to 100% correct.
- **The cross-session warm start is now documented, with numbers.** Nothing changed in
  the feature — chad has always checkpointed the stable system+tools KV prefix to disk
  and reloaded it on the next session in the same project — but it was described only in
  passing, as a `chad serve` footnote, and never measured. On the shipped model it is
  worth 75.6 s → 5.5 s to the first tool call and ~103 s → 31.4 s on the whole turn.
  See [Throughput & performance](docs/benchmarks.md).
- **The demo GIF records the warm path.** `docs/demo.tape` built its fixture in a fresh
  `mktemp` directory, which can only ever miss the warm-prefix checkpoint, so the demo
  was recording chad's worst case and then hiding the resulting minute-long prefill
  behind a timed cut. The tape now primes the checkpoint off camera and records the
  session every user gets after their first — short enough to show unbroken, with no
  hidden cut inside the turn.

## [1.13.0] — 2026-08-10

- **Per-step generation cap raised 8192 → 32768** (`CHAD_MAX_GEN_TOKENS`
  overrides it): 8192 fixed the old truncated-write bug but introduced its
  own loss class — on hard problems a long chain of thought can pin the cap
  while still inside `<think>`, so the step ends as discarded reasoning with
  no action and the next step re-derives from scratch. Trace measurement:
  2% of steps pinned the cap, 82% of those mid-think, and a failing trial
  was 2.75× more likely to contain one; an uncapped run of the same model
  almost never exceeds 8192 on its own (p99 ~4.7k), yet the rare long
  thought that does run completes real work when allowed to finish. The cap
  stays as a backstop against non-repetitive runaway garble — literal decode
  loops remain the repeat guard's job.
- **New lever: `verification_matrix` (default OFF).** After ~8 exploratory
  bash steps since the last landed change — *including after an edit has
  landed*, the case `investigation_gate` cannot see, since it freezes the
  moment any edit lands — the turn is pulled into a bounded verification
  phase. It receives the task's own requirement lines (reusing the same
  extractor `done_audit` runs, so the rows are the real predicates, not a
  paraphrase) and must close each by exactly one of: (a) causal evidence
  from a real run through the public path — a snapshot, a self-authored
  "PASS", "no error", or a check built from the same assumption as the code
  do not count — or (b) an explicit "unverified" note. That single rule both
  bounds the loop (a finite checklist has a terminal state) and blocks
  false-done; the honest-unverified escape is load-bearing, letting a turn
  finish a genuinely unverifiable requirement instead of thrashing on it.
  Re-arms up to 6 times per turn and never says a bare "call `done`", so
  `done_audit` still guards the actual completion. Targets the measured #1
  loss class: 69% of failing trials never called `done`, running a long tail
  of exploratory bash (median 39 commands vs 12 on passes) around the same
  edits a passing trial makes, until the step cap killed them.

## [1.12.0] — 2026-08-07

- **Sandbox hardening — the confinement must prove itself before it may be
  claimed:**
  - `yolo_seatbelt`'s startup probe now checks **enforcement in both
    directions** against a throwaway directory pair: the allowed write must
    land AND the denied write must not. The old probe only proved
    `sandbox-exec` could run a permissive profile — a profile failing open
    (OS drift, a malformed rule) would have reported confinement it did not
    have, the worst failure a safety lever can have. A denied write that
    lands now refuses the sandbox with a loud log; either failure runs
    unconfined and says so. (The probe promptly caught a real member of this
    class: an allow rule written against the `$TMPDIR` symlink spelling that
    Seatbelt, matching the kernel's real path, silently denied.)
  - The undo history (`~/.chad/checkpoints`, the `edit_checkpoint` shadow
    repo) is now **write-denied inside the sandbox**, closing the gap where
    it was reachable through the allowed `~/.chad` subpath — a sandboxed
    command could previously delete the very snapshots `/undo` restores
    from. Costs real commands nothing: only chad's own never-sandboxed
    process writes there.
- **Two new "safety" levers (default OFF):**
  - `seatbelt_protect_git` — opt-in tier on top of `yolo_seatbelt`: the
    workspace's git metadata (`.git`, and a worktree's external gitdir +
    common dir) becomes write-denied inside the otherwise-writable
    workspace, so an unreviewed command cannot `rm -rf .git` the project's
    history. The cost is real — every `.git`-writing git command (commit,
    add, checkout) EPERMs, sized statically at ≤2.65% of 91,910 real session
    commands, concentrated in 14% of sessions — which is why it is its own
    lever rather than part of the base profile.
  - `bash_env_guard` — spawned bash children get a filtered copy of the
    environment: variable names shaped like credentials (`…_TOKEN`,
    `…_SECRET`, `…_PASSWORD`, `…_API_KEY`, `…_ACCESS_KEY`, `…_PRIVATE_KEY`)
    are dropped, name-pattern only, values never read. A filesystem sandbox
    that still hands every command the operator's cloud keys is a half-closed
    boundary; commands that legitimately need a credential need the lever
    off (it defaults off, preserving inherit-all).
- **Two new "safety" levers (default OFF, like everything since 1.10.0) —
  blast-radius containment for unattended mutation:**
  - `yolo_seatbelt` — in yolo mode on macOS, each bash command's shell child
    runs under a Seatbelt profile (`sandbox-exec`) that denies file writes
    outside the workspace, temp dirs, tool caches, and `~/.chad`. Reads,
    network, and exec stay open, and the model process itself is never
    sandboxed — only the spawned shell. A detected denial gets a one-line
    explanation appended to the tool result so the model routes around the
    boundary instead of retrying into it. Environments where Seatbelt can't
    apply (CI, nested sandboxes) are probed once and run unconfined.
    Sized against 91,910 real session commands: 94.3% write only inside the
    allowlist; the denials are the system-admin writes the sandbox exists for.
  - `edit_checkpoint` — before a file-mutating tool lands, the workspace is
    committed to a shadow git repo under `~/.chad/checkpoints` (the project's
    own `.git` is never touched, written, or required to exist). New TUI
    commands: `/undo` reverts files to the last checkpoint, `/restore` lists
    checkpoints and reverts to a chosen one. Restores put snapshotted content
    back but never delete files created since — deleting is exactly the blast
    radius this lever contains. Snapshot cost measured at ~56ms per edit on a
    167-file repo (~84ms at 3,000 files).

## [1.11.0] — 2026-08-06

- **New tool: `definition(name)`** — jump from a *use* of a symbol to the one
  place it is really defined, following imports and aliases through the language
  server (pyright/TS/gopls/rust-analyzer/clangd/…), with the honestly-labeled
  tree-sitter name-match as fallback. The capability had existed since 1.0.7;
  no tool schema exposed it — the model could never call it. Asked at a use
  site, not the definition (asking at the definition answers with itself), so
  two files defining `target` resolve to the one your file actually imports.
  Verified across 13 fixture languages.
- **Three new "ambient state" levers (default OFF, like everything since
  1.10.0): the harness states facts in the results the model already reads,
  instead of steering it toward tools it demonstrably won't call.** Trace
  measurement over ~140k tool calls showed the model routes ~83% of its
  searching through `bash` and calls the symbolic tools ~never, under a prompt
  that already says not to — so these meet it on the route it chose:
  - `env_manifest` — a session-start toolchain inventory in the system prompt
    (compilers/interpreters with versions, notable absences, package managers;
    ~75 tokens, built once in <1s, prefix-resident). Answers the
    `which`/`--version`/`pip list` probe chains up front — measured at 3.3
    probes per failing trial, 37% of them failing.
  - `session_ledger` — one cumulative fact line on landed edits and done
    bounces: `[session] edited: x.py·parse() · wrote: answer.txt · last
    verifying run: 2 calls ago (pytest → exit 1)`. Facts with provenance,
    never instructions; revert-aware; elided when unchanged. Aimed at the
    largest measured failure class — confident `done`s built on a stale
    mental model of what changed and what was actually re-run.
  - `bash_read_skeleton` — the first time a source file's content comes back
    through `cat`/`sed`/`read`, the result carries a one-line symbol map
    (`[file] mod.py: alpha() 1-2 · Gamma 9-11`); a zero-hit `grep` for a
    symbol the tags cache knows gets its real definition site. Symbol
    intelligence with no new tool name to learn.

  Enable with `CHAD_ENABLE=env_manifest,session_ledger,bash_read_skeleton` (or
  `all`); each is instrumented (`fired()` telemetry) and A/B-able on its own.

## [1.10.0] — 2026-08-05

- **Every harness lever now defaults OFF: a default run is the bare model + tool
  loop.** Over a year of iteration, 48 named behaviors accumulated around the agent
  loop — steers, gates, reverts, nudges — each justified by a real failure in some
  trace. Clean-slate measurement (bare arms vs the full stack, same tasks, same
  serving) showed the bare loop matches the full stack's benchmark score within
  noise at substantially lower token spend, so the burden of proof has flipped: a
  lever ships ON only behind a measured, positive, pre-registered contrast. Nothing
  is deleted — `CHAD_ENABLE=<a,b>` turns individual levers on, `CHAD_ENABLE=all`
  restores the full pre-1.10 stack, and `CHAD_ENABLE=all CHAD_DISABLE=<x>` is the
  leave-one-out ablation idiom. `chad levers` still prints the registry and what's
  active; unknown names in either variable are still a startup error.
- **The TB2 benchmark agent gained `chad_enable=`** (forwarded as `CHAD_ENABLE`
  in-container) so lever A/B arms stay one flag; its default arm is now the bare
  harness.
- The never-populated `Profile.disables` field is gone; profiles are purely additive
  prompt blocks, themselves behind the (now default-off) `profile_prompt` lever.

## [1.0.9] — 2026-07-30

- **Decode is 5–7% faster on the 35B.** The MoE block — the largest remaining
  inefficiency in the per-token decode step — now runs as two custom Metal kernels
  (JIT-compiled at load, no wheel rebuild): one dispatch computes gate|up for all 8
  routed experts plus the shared expert with the SiLU epilogue in-register, the other
  folds every down-projection, the routing weights, the shared-expert gate, and the
  residual add into a single pass. Routing itself is bit-identical to stock; measured
  on the shipped checkpoint: 70.7 → 74.3 tok/s at 8k context, decode-path perplexity
  a hair *better* (the fused combine accumulates in fp32), prefill unchanged
  (756 tok/s @7k vs 723 baseline), peak memory unchanged. Engages only on the exact
  35B geometry, falls back to the stock graph anywhere else; opt out with
  `CHAD_NO_MOE_FUSED=1`.

## [1.0.8] — 2026-07-29

- **`/speech` now names an install command that can actually work.** The voice-mode
  install hint was hardcoded to `uv sync --extra speech` — true only in a git clone, so
  every published install (`uvx chad-code`, `uv tool install chad-code`) was sent to a
  command with no project to sync. An extra rides on the *install spec*, not on a
  separate step, and `speech.install_hint()` now derives the right form from how chad was
  actually installed: `uv tool install --force 'chad-code[speech]'`, `uvx --from
  'chad-code[speech]' chad`, `uv sync --extra speech` in a clone, or `uv pip install
  'chad-code[speech]'` in a plain venv.
- **Extras documented in one place.** The README install section now states the
  install-spec rule with all three commands side by side, so the PyPI project page
  carries it too. Also drops a stale line claiming LSP-precise find-refs/rename need an
  `lsp` extra — that extra is gone and precision ships in the base install as of 1.0.7.

## [1.0.7] — 2026-07-29

- **Precision code intelligence now ships in the base install.** `find_refs` /
  `rename_symbol` precision used to live behind an optional `lsp` extra
  (`serena-agent`, 33 transitive dependencies) that `uvx chad-code` never installed —
  so every published install ran name-match only. chad now drives language servers
  through its own ~350-line LSP client (`lspclient.py`) plus a declarative registry
  (`lspservers.py`, the nvim-lspconfig shape): pyright via uvx (guaranteed present on
  the uvx install path), the TypeScript 7 native LSP via npx, gopls / rust-analyzer /
  clangd / solargraph / intelephense from PATH. Zero new Python dependencies; the
  `lsp` extra and serena-agent are gone. Servers that would answer confidently-wrong
  empties without project context (clangd without `compile_commands.json`, TS without
  a `tsconfig`) are refused, keeping the honestly-labeled name-match fallback.
- **Qualified symbol paths in every language.** `view_symbol("Engine/process")`,
  `replace_symbol("Engine.process", …)` etc. now resolve the method — not a same-named
  free function — in Python, TS/JS, Go, Rust, Java, Ruby, C#, PHP, Kotlin and C++
  alike, via scope chains derived from tree-sitter spans (plus receiver/impl context
  for Go/Rust/C++, whose methods don't nest lexically). This was Python-only via
  jedi before; jedi is deleted and every language takes one code path (verified
  against jedi on this repo: 230/230 span-identical). A qualified path whose
  container doesn't match is now a miss instead of silently editing the bare name.
- **Broken grammars fixed for 4 of 12 fixture languages — and shell added outright.**
  First polyglot measurement found the language pack ships NO tags query for
  TypeScript/TSX, a PHP query that doesn't compile against the current grammar, C
  with no reference captures, and C++ missing out-of-class method definitions. chad
  now carries its own tags queries for those (`repomap._TAGS_OVERRIDE`), plus a new
  bash query the pack never had: shell functions and top-level variables now appear
  in `repo_map`/`overview`, `find_refs` finds invocations across scripts, and
  `replace_symbol` edits a shell function by name — shell is the one surface nearly
  every real repo (and 89 of 91 terminal-bench-2.1 tasks) contains. All pinned by a
  13-language coverage test.
- **Post-edit typecheck in the edit result.** When a language server is warm, every
  edit/symbol-edit result appends the server's type errors (errors only, capped,
  ~50 tokens) — a type error surfaces immediately instead of one failed test run
  later. Edits never pay a cold server start (lever: `post_edit_diagnostics`).
- **New `hover` tool.** The resolved type signature + docs of one symbol via the
  language server — one line instead of opening the defining file.
- **mcp 2.x, single code path.** The `mcp<2` cap (below) was serena-agent collateral;
  with serena gone chad runs natively on mcp 2.0 (protocol 2026-07-28). The two
  renames that fail silently through getattr defaults (`isError`→`is_error`,
  `readOnlyHint`→`read_only_hint`) are each pinned by a test that fails on the 1.x
  spelling.
- **Fixes a broken install.** `uvx chad-code` (and any other fresh resolve) crashed on
  startup with `ImportError: cannot import name 'streamablehttp_client'`. The `mcp`
  dependency was unbounded, so a clean resolve picked up the SDK's 2.0 major, which
  removed the HTTP transport chad uses, moved to `httpx2`, and split the wire types into
  a separate distribution. (The cap has since become the deliberate 2.x port above.)
- **A broken MCP SDK can no longer take the agent down.** Every other MCP failure already
  degraded — a server that's missing, misconfigured, or crashing costs you its tools and
  nothing else — but the SDK import itself ran unguarded at `chad.mcp` load, which happens
  on every Agent. It's guarded now: an incompatible SDK means no MCP tools plus one
  warning line in `/mcp`, and the rest of chad runs. Relatedly, `/mcp` no longer reports
  "no MCP servers configured" when servers *are* configured but all failed — it shows the
  warnings that explain why.
- **CI now catches this class of break.** The fresh-resolve job and the weekly install
  canary only ran `chad --help`, which exits inside argparse and never imports the modules
  that load on the first turn. Both now import every `chad` submodule against a clean
  resolve and fail if the MCP SDK guard fires.

## [1.0.6] — 2026-07-28

- **Voice mode, all local.** `/speech` in the TUI turns on push-to-talk: ctrl-t opens the
  mic (a red `● rec` pin in the status line — an open mic you can't see is a bug), ctrl-t
  again transcribes into the input box. The transcript is *reviewed* text, not a sent
  message — you read what the model heard and Enter submits, same supervision contract as
  every edit. Replies are read aloud (code blocks dropped, cut at a sentence boundary;
  ctrl-c hushes). STT is **Parakeet TDT v3** on MLX — the engine
  [Hex](https://github.com/kitlangton/Hex) ships as its default, faster than Whisper per
  clip, more accurate on dictation, and without Whisper's repetition-loop hallucination
  mode — via a copy vendored into `chad.parakeet` (Apache-2.0, from
  [parakeet-mlx](https://github.com/senstella/parakeet-mlx)); TTS is macOS `say`. Nothing
  leaves the machine and the audio never touches disk. Vendoring is deliberate: the PyPI
  packages drag torch (mlx-whisper, ~2 GB) or librosa's numba/scipy tree (parakeet-mlx)
  for code paths MLX-format weights never run, so `uv sync --extra speech` adds exactly
  one package — the mic library (sounddevice). The tokenizer vocabulary rides inside the
  model repo, so no data blobs ship in chad. Dictation hygiene is built in:
  trailing/leading silence is trimmed before the model sees it, and a repetition-collapse
  pass keeps any decode loop out of the input box. The weights are **quantized to 8-bit
  at load** (no separate quant repo): A/B'd against bf16 on a 24-clip multi-voice
  battery — transcripts identical up to case/spacing, twice *more* correct — for 786 MB
  resident instead of 1296 and ~40% faster decode. Tune with `CHAD_STT_MODEL` (default
  `parakeet-tdt-0.6b-v3`, multilingual; ~2.5 GB fetched on first use), `CHAD_STT_QUANT`
  (`8` default · `4` halves memory again, clean on the battery but unproven on noisy
  mics · `none` for bf16), `CHAD_VOICE`, `CHAD_SPEECH_RATE`.
- **Dictation length is linear, not quadratic.** The encoder ships as `rel_pos` with
  `att_context_size [-1,-1]` — full global attention, so a take's cost grows with the
  *square* of its own length, on the same GPU the coding model is resident on. chad now
  switches it to the banded local kernel at load: the score matrix goes from `T×T` to
  `(T, 2w+1)`, and w=256 encoder frames is ±20.5s of audio at 12.5 frames/s, so a
  dictation take still sees its whole self. The transcript is **byte-identical** to full
  attention on a real clip (and 8-bit local is byte-identical to bf16 local). A 359s take
  now decodes in 3.9s with peak memory flattening (58s→2.0 GB, 175s→3.1, 359s→3.3) where
  full attention keeps climbing. The switch happens *before* quantization, because
  `set_attention_model` rebuilds the attention modules and `load_weights` rejects a
  quantized layer's scales/biases. A take is also capped at 600s as a backstop: recording
  doesn't stop and the status line says so, the take just stops growing — a mic left open
  is truncated, never lost.
- **`/speech` off gives the memory back, and enable tells you what's broken.** Turning
  voice mode off now unloads the STT weights (747 MB → 0 measured), not just the mic —
  it won't fire mid-transcription, where the worker still holds the model. Enable-time
  validation covers the two failures that were previously invisible until after you'd
  spoken: a misspelled `CHAD_VOICE` (`say` exits nonzero, so nothing ever raised — you
  just got silence forever; now it names the typo and suggests the nearest real voice)
  and a bad `CHAD_STT_QUANT` (which only raised from inside the decode). Both warn rather
  than block — a machine without `say` can still dictate. And a transcript that finishes
  after you've turned `/speech` off is discarded with a note instead of typing itself
  into an input box in a mode you already left.
- **Voice mode capture + correction, borrowed from the best.** Three ideas adapted from
  [Hex](https://github.com/kitlangton/Hex) (MIT), the open-source macOS dictation app:
  while `/speech` is on the mic stays warm feeding a ~1s ring buffer, and each take is
  seeded with 0.45s of *pre-roll* from before the keypress — opening a CoreAudio device
  takes 100–300ms, so a cold-opened mic clips your first syllable ("ix the failing
  test"). The status line says `mic open` the whole time, because an open mic you can't
  see is a bug; `/speech` off releases it. **esc during a take discards it** instead of
  transcribing — a mistaken recording shouldn't cost a decode plus an input-box cleanup.
  And a personal **word table** (`~/.chad/speech_words.json`, or `CHAD_SPEECH_WORDS`) of
  `{"heard": "meant"}` fixes what no ASR model can — your identifiers: `{"pie test":
  "pytest", "you vee": "uv"}`. Case-insensitive, whole-word, longest match first,
  loaded fresh each take; `/speech` reports the count (or the parse error) at enable.
- **numpy 2 allowed.** The `<2` cap dated to 1.0.0 and encoded no known break — it also
  blocked modern ASR dependencies that floor at numpy 2. Now `>=1.26,<3`, verified on
  numpy 2.4.6: full unit gate, live on-device transcription, and `chad prove` 4/4
  (Ornith 9B smoke model) at normal throughput.
- **You can see what you're approving.** The confirm prompt used to render into the
  one-row status line with newlines flattened to `⏎` and a 160-character clip, so a
  multi-line bash command was unreadable — approving it was approving blind. Approvals
  now open a panel above the input that shows the command on its own lines (bounded, so a
  giant heredoc can't swallow the screen), names in plain words what is about to happen
  ("chad wants to run a terminal command"), and puts the destructive-command warning next
  to the command instead of in scrollback.
- **New demo GIF.** The old one predated the banner entirely (no logo, a dead model id,
  and a fixture that no longer matched the checked-in tape). The new one is a 35B session
  end to end in 51 seconds: banner, type-ahead while the weights load, the model finding
  the cent that floor division loses, fixing it, verifying itself, and your own `pytest`
  confirming it stuck.
- **`auto-accept edits` now means what it says.** It auto-approved *everything*, bash
  included. It now auto-approves file edits only — terminal commands and mutating MCP
  tools still ask, which is the mode most people actually wanted. The old
  approve-everything behavior is unchanged but now has its own name, `yolo`, still where
  `--yolo` starts you and now reachable with shift-tab: `normal → auto-accept edits →
  yolo → plan`. A sub-agent's `tools: "all"` request is honored only under `yolo`, since
  `all` includes the shell.

## [1.0.5] — 2026-07-26

The release that makes a 24 GB Mac a first-class target: it runs the 35B now, a Linux
container can drive the real local MLX model through `chad serve` instead of a different
quantization on a remote box, and the CLI surface is smaller and honest — `serve`, `prove`
and `levers` are real subcommands, and five harness-only governor flags became `CHAD_*`
env vars. Plus completion and reasoning-budget accuracy, long-running commands that
survive their timeout, a destructive-command guard that stops crying wolf, and
long-context decode throughput that ships to a `uvx` install — measured end-to-end on
stock PyPI mlx, no custom wheel anywhere. Each behavior change is individually reversible
via `CHAD_DISABLE`.

- **24 GB Macs now get the 35B.** The 35B's floor was 32 GB because its working set
  SIGKILLed a 24 GB machine mid-turn. The fused attention kernel and the
  8-bit-from-the-start KV cache it enables cut the per-token cache cost enough to give the
  headroom back, and the compaction trigger sizes itself from the live Metal budget rather
  than a fixed constant, so a tight box narrows its window instead of dying. 16/18 GB
  still get the 9B, and `--model 9b` puts a 24 GB box back on the small model.
- **`--model` replaces reaching for an env var to change model.** Takes `35b`, `9b`,
  `auto`, or any Hugging Face repo id / local model dir; works on `chad` and `chad serve`.
  `CHAD_MODEL` still works and the flag outranks it, so a globally exported var can't pin
  every run, and `--model auto` forces the RAM-aware pick even when the env var is set.
  Forcing `35b` on a box whose RAM is too small (or unreadable) is honored but warns
  first — chad advises, you decide.
- **`serve`, `prove` and `levers` are real subcommands** with their own `--help`. They
  were dispatched on the literal task string, so `chad --help` never mentioned them while
  still listing `--host`/`--port` as "`chad serve` only" — flags that parsed fine and were
  then silently ignored on every other invocation. `--host`/`--port` now belong to
  `chad serve` and are rejected elsewhere. `chad --levers` still works as an alias.
- **`chad --help` lists 12 flags instead of 19.** The unattended-run governor knobs
  (`--think-ceiling`, `--turn-budget-tokens`, `--turn-budget-s`, `--auto-continue`,
  `--review-pass`) are set by benchmark harnesses, never by hand, and every one already
  had a `CHAD_*` twin, so the flags are **removed** rather than hidden — passing one is now
  an error instead of a silent no-op. `CHAD_AUTO_CONTINUE` fills in the one twin that was
  missing, and the bundled TB2 adapter (`benchmarks/tb2/harbor_chad_tb2.py`) sets all three
  it used through the `CHAD_*` env dict it was already building. `--think-budget` stays on
  the CLI: unlike the rest it is a capability trade a person reaches for interactively.
- **A dead remote backend explains itself.** An unreachable `--base-url` exited through a
  22-line traceback ending in `chad.base_engine.BackendError`, which reads as a chad crash
  rather than "the server you pointed me at isn't up". Now problem/cause/fix, like the
  model-load and download failures.
- **Removed the draft-model code path.** chad has been single-model since before 1.0;
  `Engine(draft_id=...)` was never set by any caller, but its branches still shaped cache
  construction, KV-quant resolution, warm-prefix eligibility and prefill. Prompt-lookup
  decoding is unaffected — it shares the word "draft" and none of the machinery.
- **`chad serve` — drive the local MLX model from a Linux container.** chad's remote arm
  (`--backend llama`) exists because MLX can't run in a benchmark container, which in
  practice meant measuring a *different quantization* of the model on a remote GPU box.
  `chad serve` exposes the in-process MLX engine — real prefix cache and all — over the
  same llama.cpp `/completion` protocol that arm already speaks, so the container drives
  the model people actually run, unchanged and with exact server-side timings.
  `--host`/`--port` (`CHAD_SERVE_HOST`/`CHAD_SERVE_PORT`), loopback and unauthenticated by
  default; `CHAD_SERVE_API_KEY` guards a wider bind. One KV cache means one agent at a
  time; concurrent clients queue.
- **Cache quarantine and warm-prefix come back over the wire.** Against a stock llama.cpp
  server these are unavoidable no-ops (its cache is opaque and its disk isn't ours). A
  `chad serve` server advertises both in `/props` and the client feature-detects, so a
  sub-agent no longer evicts the main transcript's prefix and the stable system+tools
  prefix warm-starts from disk. Nothing changes against a real llama-server, and a failed
  call degrades to the old no-op — these are latency, never correctness.
- **A client that stops reading can no longer take the server down.** Streaming wrote
  each token to the socket from the one thread allowed to touch MLX, with no timeout on
  it — so a client that stopped draining without disconnecting (a suspended container, a
  slept laptop) blocked that thread indefinitely and no other request could be served,
  while `/health` still answered `ok`. A blocked write never raises, so the hung-up-client
  cancel couldn't fire either. Generation now hands SSE lines to the request's own thread
  through a bounded queue: the engine runs ahead of a slow reader instead of being paced
  by it, and a peer that stops reading is written off the same way a disconnected one is.
- **A request no longer silently zeroes the server's sampler config.** `min_p`, `top_p`
  and `temperature` absent from a `/completion` body were defaulted to 0.0 and applied
  anyway, wiping a server started with `CHAD_MIN_P`/`CHAD_TOP_P` on essentially every
  request (the client only sends those knobs when they're armed) and forcing greedy
  decoding. Absent now means "leave it alone"; an explicit `0.0` still disarms a knob for
  that request only.
- **Generated token ids on the wire are the engine's own.** They were recovered by
  slicing the engine's cache past the prompt, which only holds on the main decode path —
  the prompt-lookup path came up one token short every turn, and after a Metal OOM the
  client was told a prefix was resident when the cache had been dropped. The engine now
  reports what it generated, and says so when it reset the cache, so the client's mirror
  and its prefill estimates stay honest on every path.
- **Long turns stopped paying quadratic CPU to watch for stop markers.** The remote
  backend re-scanned the entire generated text after every token; at 16k tokens that was
  846ms of pure scanning on the thread draining the stream. Now incremental: 4.5ms.
- **A long cold prefill no longer kills the turn it is working on.** The stream stayed
  byte-silent from the response headers until the first token, and HTTP clients measure a
  stall in bytes, not in your progress — chad's own passes its timeout to `urlopen`, which
  applies it per read. A big prefill therefore timed out just before the first token, and
  because a socket timeout looks transient the agent re-issued the step and paid for the
  same prefill again. The stream now sends an SSE comment during silence; stock clients
  discard it, so nothing on the wire changes for llama.cpp.
- **A prompt that cannot fit is a 400, not a Metal OOM.** Nothing compared the prompt
  against the context window before prefilling it, and `n_predict` was never clamped to
  the room left beside the prompt — so a client that mis-budgeted (a stale pinned context,
  a plain `curl`) walked the engine into an allocation it might not survive, taking every
  other client with it. `/completion` and `/warm` now refuse an oversized prompt up front
  and clamp the generation budget to what the window can hold. The admission wall is
  **live**, not the number pinned at load: the Metal budget is blind to other processes,
  so a docker stack or a second model started afterwards takes physical pages the KV cache
  needs 1:1, and a prompt that fit an hour ago no longer does. `/props` keeps advertising
  the stable window clients budget against; `/health` reports `safe_ctx` and
  `ctx_pressure` so a tightened wall is visible before a request bounces off it.
- **`chad serve` honors `CHAD_TEMP` / `CHAD_MIN_P` / `CHAD_TOP_P`.** It built its own
  engine and read none of them, so a server started with a sampler config sampled as if
  it had none — the one drift the server exists to eliminate. The three now travel as a
  single shared call the CLI and the server both make, so they cannot drift apart again.
- **Long-context decode is faster on both models.** The fused attention kernel's
  split factor now widens past 16k context instead of staying flat: measured
  end-to-end (one process, interleaved arms, adopted only where the spread cleared
  1.000), the 35B decodes **+1.5% at 32k** and +0.6% at 16k, the 9B **+0.5% at
  32k**, both unchanged at 8k where flat was already optimal. It is the same math
  on a different grid — the split only regroups the partials pass 2 combines — and
  the widened tier gets its own kernel-vs-reference test plus a retile-agreement
  case at that size.
- **`CHAD_FUSED_LAYER` is removed.** The opt-in fused GDN+MoE compiled region was
  measured on real weights against the two-call path it replaced and moved decode
  1.001x-1.002x — indistinguishable from noise — so the code is gone rather than
  shipped as a dead knob. The measurement lives in the source so the idea isn't
  re-derived. Setting the var now does nothing.
- **`CHAD_NO_MLX_TUNING` is removed, along with the tuning it disabled.** The `MLX_*`
  runtime knobs (`MLX_METAL_FAST_SYNCH`, `MLX_MAX_OPS_PER_BUFFER`,
  `MLX_MAX_MB_PER_BUFFER`) were swept on the 35B and every arm lost 1-4% at both 8k
  and 32k, so chad now sets none of them and the module that applied them is gone
  rather than shipped as an empty table with a flag to switch it off. mlx reads
  these vars directly if you want to experiment.
- **A `done` with nothing landed gets the task's own requirements back, once.**
  Previously, ending a turn with no landed-and-verified change stopped the turn
  immediately and banked a progress note — so the done-audit, which quotes the task
  statement's requirement lines and reports what actually exists on disk, never ran
  on exactly the turns that needed it most. That ending now hands off to a single
  audit bounce first, in context with the work the turn already did; a second empty
  ending stops as before. (`audit_churn_handoff`)
- **Reasoning truncated at the token cap now counts against the reasoning budget.**
  A generation that hit the raw output cap while still inside `<think>` credited
  zero reasoning tokens, so the per-turn budget was blind to the largest thinks
  there are — one full cap each — and its throttle never engaged on the turns that
  overspent the most. Those tokens are now counted. No threshold or clamp changed;
  only what the budget can see. (`capped_think_credit`)
- **A `bash` command that outruns its timeout keeps running instead of being killed.**
  It moves to the background rather than having its process group killed: output keeps
  streaming to a file named in the result, ending with an `[exit <code> at HH:MM:SS]`
  footer when it finishes, so a long install, build, or download is not thrown away
  and re-run from zero. Bounded by design — at most two at a time, an absolute
  lifetime each, and all of them terminated when chad exits or is signalled. A user
  interrupt still kills outright. (`bash_auto_background`)
- **The destructive-command guard screens catastrophes, not cleanups.** The
  recursive-delete check matched *any* absolute path, and in a headless container run
  every real path is absolute — so ordinary scoped deletes like
  `rm -rf /tmp/test-deploy` were refused, over and over, while the result claimed
  `[denied by user]` when no user was there. The screen now fires on targets whose
  loss is actually catastrophic — the filesystem root, top-level directories, home
  trees at any depth, the whole cwd or its parent, a glob that empties a top-level
  directory — and passes deeper scoped paths. It also screens every target of every
  `rm` in a compound command, where the old single-target check saw only the first.
  When it does block with nobody to ask, the result now says the guard (not a person)
  refused, and how to narrow the delete. mkfs / dd-to-device / fork-bomb / `curl|sh`
  screens are unchanged. (`scoped_destructive_guard`)
- **Unattended runs no longer strand a third of their time budget.** Extra fresh
  attempts after a stalled turn were only granted while more than half the wall
  budget remained, so a task whose turns kept hitting the step cap ended for good
  with 25-50% of its time unspent. Extras now keep flowing while more than a quarter
  remains; the absolute relaunch ceiling and the minimum-remaining-time floor for
  any relaunch are unchanged. (`late_continue_replenish`)
- **The system prompt steers final verification at the task's own stated check.** A
  model that was bounced for unverified work would usually re-verify — with a weaker
  check than the task named (file-exists for a content requirement, a hand-rolled
  probe instead of the stated command) — then finish wrong with most of its time
  unused. One prompt block now says: run the named check end-to-end, read its output,
  and treat existence as proof of nothing, with a WRONG/CORRECT pair.
  (`steer_verify_specific`)

Also fixed:

- **`chad --version` reported the wrong version.** `__version__` had drifted from the
  packaged version, so 1.0.3 and 1.0.4 both identified themselves as 1.0.2.

## [1.0.4] — 2026-07-22

Tool-result economics: three additions, each individually reversible via `CHAD_DISABLE`.

- **Edits survive typographic-punctuation drift.** A fourth edit-match rung: when
  exact, escape-normalized, and whitespace-flexible matching all miss, the edit
  retries with curly quotes, en/em dashes, ellipsis, and non-breaking spaces folded
  to ASCII on both sides — the drift when the model re-types prose or docstrings it
  saw rendered (in either direction). A unique match is still required, and the
  result discloses the recovery.
- **Duplicate read-only output is elided.** When a `read`/`grep`/`glob`/symbol-tool
  result comes back byte-identical to a result still in the transcript, chad appends
  a short pointer to the earlier copy instead of re-sending the full body — on a
  non-trimmable prefix cache every duplicate body is prefill paid again on every
  later step. Byte-equality against the live transcript is the safety proof: a
  changed file, different arguments, or a compaction rewrite all break equality, so
  content is only elided while a verbatim copy is provably still in context.
- **Sub-agent reports with no evidence are flagged.** A `task` sub-agent that
  returns a confident, non-empty report having dispatched zero tools answered from
  model memory, not this repository; its folded result now carries an explicit
  "verify with grep/read before relying on it" warning. Warn-not-reject on purpose:
  a re-spawn doubles the local GPU cost, and a wrongly-rejected report breaks the
  turn while a wrongly-accepted one merely restores the old behavior.

Plus a privacy default flip:

- **Local diagnostic traces are now opt-in (privacy-first default: off).** The
  readable `~/.chad/session.log` trace — user query, tool-call args (bash commands,
  write/edit content), and result previews — and the persistent input history at
  `~/.chad/history` are no longer written by default. chad is a local, single-user
  agent so nothing ever left the machine, but the log still landed plaintext previews
  under `~/.chad`, so it's now enabled only when you opt in with **`CHAD_SESSION_LOG=1`**.
  `CHAD_NO_SESSION_LOG=1` still works as a hard kill switch and wins over the opt-in.

## [1.0.3] — 2026-07-21

Guardrail-interaction fixes: three cases where the model was doing fine but
overlapping guardrails ended the turn early or accepted a non-answer.

- **A malformed tool call is never accepted as a final answer.** When the model
  slips into a wrong tool-call dialect, garbles now get their own re-nudge budget
  (separate from the token-cap-truncation counter), a canonical call exemplar once
  it's stuck, a scrub of the previous garbled message so the model stops
  few-shotting its own broken dialect, and — if the budget runs out — a clean
  hard stop with a banked progress note instead of shipping the garble as the
  answer. On by default; reversible via `CHAD_DISABLE`.
- **Done-audit re-bounce for still-missing deliverables.** If the audit flags a
  task-named output path as absent and it's *still* absent when the model tries to
  finish (with real time left on the budget), chad bounces once more naming only
  the missing path, then accepts unconditionally. Stops a required file from going
  unwritten while the turn ends "successfully."
- **Investigation gate exempts ops commands.** A bash step that isn't provably
  read-only (`git merge`, `apt-get install`, redirects, `make`, …) now counts as
  action, not investigation, so the "you've only been looking, make an edit" gate
  no longer fires in the middle of a legitimate ops workflow.

## [1.0.2] — 2026-07-20

Reliability tuning for long, budgeted tasks, plus one interactive papercut fix.

- **Syntax gate no longer flags prose & data files.** Plain-text deliverables — a
  `.txt` answer file, `requirements.txt`, markdown, CSV/TSV — were being run through a
  tree-sitter grammar (the language pack maps `.txt` → VIMDOC) and warned on, sometimes
  reverted, at exactly the write that produced the deliverable. The gate now polices
  code languages only; prose/data formats are skipped uniformly across warn, edit-revert,
  and write-reject.
- **`run`-style tasks no longer bail with prose.** System-state asks ("start the
  service", "boot the image", "install X") are completable with zero file edits, and
  used to fall through to the weakest completion path — a give-up in prose could ship
  nothing (qemu-startup did, with most of the wall unspent). They now get their own
  intent class that arms the anti-bail nudges, while still completing cleanly with zero
  edits (the no-empty-diff "done" gate only ever applied to edit tasks).
- **Reasoning budget throttles instead of muting.** Once a turn's cumulative
  reasoning-token budget is spent, chad now forces one no-think action step per ~3k
  further reasoning tokens (a duty cycle) rather than muting thinking for the rest of the
  turn — thinking is restored as soon as the model stops over-spending, avoiding the
  garbled tool-call tails a blanket mute produced.
- **Wall-aware auto-continue.** When most of a task's wall budget is still unspent, an
  exhausted turn is granted a fresh relaunch (bounded), instead of giving up after a
  fixed two attempts with the clock barely touched.
- **Rejected "done" no longer poisons the relaunch.** When a completion claim is
  rejected for landing no verified change, the carried-forward progress note now leads
  with a warning that the claim was rejected and drops any hypothesis that itself asserts
  completion — so a relaunch stops inheriting "already complete and verified" as fact and
  re-confirming it.

## [1.0.1] — 2026-07-19

First complete release: a single-user coding agent that runs **entirely locally on
Apple Silicon** — Claude-Code-style tool use, plan mode, and a full-screen TUI, driven
by an Ornith model picked for your RAM (35B MoE at ≥32 GB, 9B dense below). One
command: `uvx chad-code`.

### The agent

- **Full-screen TUI**: shift-tab permission modes (normal / auto-accept / plan), a
  type-ahead message queue, mid-turn interrupt, mid-run steering (keep typing while it
  works — injected between steps, no re-prefill), and a live status line (↑prefilled /
  ↓generated counts, advancing % on a full re-prefill).
- **Sessions**: resume (`-c`) and list-and-fork (`--resume`) — copy-on-resume, so a
  resume never overwrites the session it branched from.
- **Extensions**: Agent Skills ([agentskills.io](https://agentskills.io)) and MCP
  servers (stdio & Streamable HTTP; OAuth behind `CHAD_MCP_OAUTH=1`), with a
  project-trust gate — a project's `./.mcp.json` servers don't start until `/mcp trust`.
- **Sub-agents** (`task` tool): open-ended exploration runs in a quarantined context
  with a read-only toolset, so the main transcript stays small and the warm cache
  survives the spelunking.

### The engine

- **Persistent prefix KV cache** — the core design: the transcript is kept a strict
  token-prefix of the live cache, so each step prefills only what was appended. The
  stable system+tools prefix checkpoints to disk (a cold start loads it instead of
  re-prefilling); a divergence inside the last turn (a truncated generation
  re-rendered, a retried prompt) takes a **bounded rewind** — snapshot-restore the
  recurrent state, native-trim the attention KV, re-feed one turn — instead of a
  full-transcript rebuild. Bit-exactness pinned by test on the hybrid SSM/attention
  cache.
- **35B-on-24GB stability**: Metal allocator clamps installed at load; a Metal OOM
  inside a prefill chunk rolls the cache back exactly, halves the chunk and retries
  (mlx ≥ 0.32 required for catchable OOMs); adaptive per-chunk prefill sizing
  (MoE 2048 / dense 512, decaying under pressure — worth ~+14% prefill on the 35B);
  the RAM-aware compaction trigger respects host-physical pressure and re-checks per
  turn; compaction that cannot get under the window latches instead of destroying the
  warm cache every step (the old behavior cost a measured 26–28 s per step).
- **Correct sampling off the main thread**: MLX's implicit-key RNG never advances on
  non-main threads, so temp>0 decoding there was quasi-greedy with one frozen noise
  vector (identical prompts → byte-identical responses, markedly loop-prone). An
  explicit split-per-draw key chain (`_KeyedSampler`, fresh entropy per generation)
  fixes it on every thread; greedy decoding is unchanged.
- **Remote arm** (`--backend llama`): the same harness against a llama.cpp server's
  raw `/completion` — token-id prompts (no double chat-template), real cache
  telemetry, `<think>` passed back verbatim. This is the Terminal-Bench arm; see
  `benchmarks/tb2/`.

### Reliability on a small model

The bet: for a C+ student, the harness is worth more than a model upgrade. Every
lever below exists because a logged failure demanded it.

- **Tool calls parsed in four dialects** (JSON, fenced, XML function-call, and the
  hybrid garble a quantized model emits under sampling), then schema-coerced with a
  typed self-repair loop — the model is shown exactly which fields are wrong instead
  of regenerating blindly.
- **Edits go through a forgiveness cascade** (exact → escape-normalized →
  whitespace-flexible with the file's own indentation), and line-addressed
  `replace_lines`/`insert_lines` fit indentation for you. An edit that would newly
  break the file's parse is **reverted, not landed** — with visible-whitespace echoes
  so the model copies real indentation instead of re-guessing.
- **Guard rails with teeth**: loop/repetition/thrash detection with bounded nudges,
  verify-before-done (a display command exiting 0 is not verification), a done-audit
  that quotes the task's own requirements back, a no-empty-diff gate on action tasks,
  and a runaway-turn governor that banks a deterministic progress note and relaunches
  fresh instead of grinding a poisoned context.
- **Progress-aware step cap**: a turn that keeps landing *and verifying* changes earns
  extensions (ceiling 4×); one that stalls banks its progress note so
  `continue`/`--auto-continue` resumes instead of the task dying at the prompt.
- **Bounded prefill everywhere**: every tool result is capped before it hits the
  transcript, and a multi-call step shares one output budget — a whole-file read or
  wide grep can no longer stall the next turn 20–30 s.
- **Degenerate-repetition stop**: decode locking into repeating one short string
  (minutes of dead generation per occurrence) is detected within a few hundred
  tokens; the step is cut off and the model nudged out of the loop.

### The models

- **35B `UD-Q2_K_XL` quant improved at the same speed**: 3-bit expert
  down-projections (3.09 bits/weight, ~13.4 GB resident); held-out code perplexity
  7.25 → 6.86 with prefill/decode unchanged — decode reads only the 8 active experts,
  so the extra bits are effectively free.
- **A 6-bit build for big-memory Macs**:
  [`Ornith-1.0-35B-Q6-MLX`](https://huggingface.co/nathansutton/Ornith-1.0-35B-Q6-MLX)
  (~28.5 GB; needs ≥48 GB) — run it with `CHAD_MODEL=<repo>`.

### Safety & first run

- Catastrophic-bash seatbelt (screened even in `--yolo`; blocked headless),
  deterministic post-edit syntax gate, minimal environment for stdio MCP subprocesses,
  sessions stored `0600`, secret-redacted diagnostic log.
- **`chad prove`**: a two-minute offline smoke test — four tiny fix-it tasks through
  the real agent loop, mechanically verified, network-blocked, timed. A proof of
  life, not a benchmark.
- Disk preflight before the model download (refuses with the shortfall instead of
  dying at 70%); unknown-RAM machines get the safe 9B; guard stops say what to do
  next and point at the troubleshooting symptom map.

### Benchmarks & docs

- **Terminal-Bench reproduction kit** (`benchmarks/tb2/`): the exact Harbor adapter,
  runners (including the leaderboard-compliant `run_tb21_submit.sh`), and the ATIF
  trajectory validator behind the README chart — serve an Ornith GGUF with llama.cpp
  yourself and check the number rather than trust it.
- Design & internals, configuration reference, throughput docs (reproduce with
  `chad-bench`), troubleshooting symptom map, release checklist (`RELEASING.md`),
  and a demo GIF regenerated from a checked-in vhs tape so it can't rot silently.
