"""Build src/chad/qwen4_draft_vocab.bin: the token ids Qwen4's draft head scores.

A draft step picks its token from a slice of the output matrix (engine._DraftHead)
instead of all 248k rows. This ranks the rows worth keeping:

  1. every token chad's agent emitted in the polyglot trajectories
     (benchmarks/polyglot/_runs/*/trajectories), most frequent first;
  2. then the most frequent tokens of source files and of prose files (md, rst,
     txt, README) under the given roots, the two kinds weighted equally, until the
     list is full.

The list only decides which drafts can be right, never what the model outputs, so a
stale list costs speed and nothing else. Rebuild it when the tokenizer changes:

    uv run python tools/draft_vocab.py TOKENIZER_JSON [ROOT ...]

Prints the held-out miss rate (one run's generated tokens against a list built from
the others) before it writes the file.
"""
from __future__ import annotations

import collections
import glob
import json
import os
import random
import sys

import numpy as np

ROWS = 65536
RUNS = os.path.join(os.path.dirname(__file__), "..", "benchmarks", "polyglot", "_runs")
OUT = os.path.join(os.path.dirname(__file__), "..", "src", "chad", "qwen4_draft_vocab.bin")
EXTS = ("py", "rs", "go", "ts", "tsx", "js", "java", "c", "h", "cpp", "sh", "toml",
        "json", "yaml", "html", "css", "sql", "rb", "swift", "kt")
PROSE_EXTS = ("md", "rst", "txt")
FILES_PER_EXT = 400
PROSE_FILES = 6000
BYTES_PER_FILE = 24_000


def agent_text(path: str):
    """What the agent generated in one trajectory, a step at a time."""
    with open(path) as f:
        steps = json.load(f).get("steps", [])
    for s in steps:
        if s.get("source") != "agent":
            continue
        think = s.get("reasoning_content")
        # Every step ends with the turn's end token; the trajectory leaves it out.
        yield ((f"<think>\n{think}</think>" if think else "") + (s.get("message") or "")
               + "<|im_end|>")


def sample_files(roots: list[str]) -> tuple[list[str], list[str]]:
    """(source files, prose files) under `roots`: a fixed sample of each."""
    by_ext: dict[str, list[str]] = collections.defaultdict(list)
    prose: list[str] = []
    for root in roots:
        for d, dirs, names in os.walk(root):
            dirs[:] = [x for x in dirs if not x.startswith(".")]
            for n in names:
                ext = n.rsplit(".", 1)[-1]
                if ext in EXTS:
                    by_ext[ext].append(os.path.join(d, n))
                elif ext in PROSE_EXTS or n.startswith("README"):
                    prose.append(os.path.join(d, n))
    rng = random.Random(0)
    source = []
    for ext in sorted(by_ext):
        files = sorted(by_ext[ext])
        rng.shuffle(files)
        source += files[:FILES_PER_EXT]
    prose.sort()
    rng.shuffle(prose)
    return source, prose[:PROSE_FILES]


def main() -> int:
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(sys.argv[1])
    roots = sys.argv[2:]

    def enc(s: str) -> list[int]:
        return tok.encode(s, add_special_tokens=False).ids

    by_run: dict[str, collections.Counter] = {}
    for run in sorted(os.listdir(RUNS)):
        c: collections.Counter = collections.Counter()
        for p in glob.glob(os.path.join(RUNS, run, "trajectories", "*", "*.json")):
            for text in agent_text(p):
                c.update(enc(text))
        if c:
            by_run[run] = c
    emitted: collections.Counter = collections.Counter()
    for c in by_run.values():
        emitted.update(c)
    print(f"agent output: {sum(emitted.values())} tokens, {len(emitted)} distinct, "
          f"{len(by_run)} runs")

    def counted(paths: list[str]) -> collections.Counter:
        c: collections.Counter = collections.Counter()
        for p in paths:
            try:
                with open(p, errors="ignore") as f:
                    c.update(enc(f.read(BYTES_PER_FILE)))
            except OSError:
                continue
        return c

    # Each kind's counts as shares of that kind, summed: neither outvotes the other.
    broad: dict[int, float] = collections.defaultdict(float)
    for kind, paths in zip(("source", "prose"), sample_files(roots), strict=True):
        c = counted(paths)
        total = sum(c.values())
        print(f"{kind} files: {total} tokens, {len(c)} distinct")
        for t, v in c.items():
            broad[t] += v / max(total, 1)
    by_share = sorted(broad, key=lambda t: -broad[t])

    def ranked(counts: collections.Counter) -> list[int]:
        ids = [t for t, _ in counts.most_common()]
        have = set(ids)
        ids += [t for t in by_share if t not in have]
        return ids[:ROWS]

    held = max(by_run, key=lambda r: sum(by_run[r].values()))
    rest: collections.Counter = collections.Counter()
    for run, c in by_run.items():
        if run != held:
            rest.update(c)
    for n in (16384, 32768, ROWS):
        kept = set(ranked(rest)[:n])
        total = sum(by_run[held].values())
        miss = sum(v for t, v in by_run[held].items() if t not in kept)
        print(f"held-out run {held}: top {n} rows miss {miss / total:.3%} of its tokens")

    ids = ranked(emitted)
    np.array(ids, dtype="<u4").tofile(OUT)
    print(f"wrote {len(ids)} ids to {os.path.relpath(OUT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
