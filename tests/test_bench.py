"""Tier-1 tests for chad-bench's CLI wiring (bench.py). No model load.

Regression origin: a dogfood replace_symbol rewrite of `main` silently dropped the
--context-tokens argparse line while _run_agentic still read args.context_tokens, so
`chad-bench --agentic` crashed with AttributeError. The rewrite parsed cleanly — the
edit gate can't see semantic drift — so the arg↔consumer contract gets a real test.
"""
import os

from chad import bench


def _local_model(monkeypatch, tmp_path):
    """A local model dir named by CHAD_MODEL: the real model resolution takes it as the
    override, and there is nothing to download for a directory."""
    model = tmp_path / "model"
    model.mkdir()
    monkeypatch.setenv("CHAD_MODEL", str(model))
    return str(model)


def test_agentic_wires_context_tokens(monkeypatch, tmp_path):
    """`chad-bench --agentic` must reach _run_agentic with the parsed --context-tokens
    (default 24000) — the exact call that regressed."""
    model = _local_model(monkeypatch, tmp_path)
    seen: dict = {}

    def run_agentic(mid, why, ctx):
        seen.update(mid=mid, ctx=ctx)
        return 0

    assert bench.main(["--agentic"], run_agentic=run_agentic) == 0
    assert seen == {"mid": model, "ctx": 24000}
    seen.clear()
    assert bench.main(["--agentic", "--context-tokens", "12000"],
                      run_agentic=run_agentic) == 0
    assert seen["ctx"] == 12000


def test_chunk_arg_exports_env(monkeypatch, tmp_path):
    """--chunk reaches the engine via CHAD_PREFILL_CHUNK before any benchmark runs.

    bench.main writes os.environ directly, so clean up with save/restore — a
    monkeypatch.delenv AFTER the write would make teardown restore the leaked value
    (delenv records the current value to put back), poisoning later engine tests."""
    _local_model(monkeypatch, tmp_path)
    prior = os.environ.pop("CHAD_PREFILL_CHUNK", None)
    try:
        assert bench.main(["--agentic", "--chunk", "128"],
                          run_agentic=lambda mid, why, ctx: 0) == 0
        assert os.environ.get("CHAD_PREFILL_CHUNK") == "128"
    finally:
        if prior is None:
            os.environ.pop("CHAD_PREFILL_CHUNK", None)
        else:
            os.environ["CHAD_PREFILL_CHUNK"] = prior


def test_replay_wires_the_trajectory_steps_and_budget(monkeypatch, tmp_path):
    model = _local_model(monkeypatch, tmp_path)
    seen: list = []

    def run_replay(mid, why, path, steps, gen_tokens):
        seen.append((mid, path, steps, gen_tokens))
        return 0

    assert bench.main(["--replay"], run_replay=run_replay) == 0
    assert bench.main(["--replay", "t.json", "--steps", "3", "--gen-tokens", "64"],
                      run_replay=run_replay) == 0
    assert seen == [(model, "", 6, 384), (model, "t.json", 3, 64)]


def test_trajectory_turns_are_the_transcript_before_each_agent_step():
    trajectory = {"steps": [
        {"source": "system", "message": "sys"},
        {"source": "user", "message": "do it"},
        {"source": "agent", "message": "\n\n<tool_call>read</tool_call>",
         "reasoning_content": "look first\n",
         "observation": {"results": [{"content": "file text"}]}},
        {"source": "agent", "message": "done"},
        {"source": "agent", "message": "really done"},
    ]}
    turns = bench.trajectory_turns(trajectory, steps=6)
    assert [label for label, _ in turns] == ["step 3", "step 4", "step 5"]
    assert turns[0][1] == [{"role": "system", "content": "sys"},
                           {"role": "user", "content": "do it"}]
    assert turns[1][1][2:] == [
        {"role": "assistant",
         "content": "look first\n</think>\n\n<tool_call>read</tool_call>"},
        {"role": "tool", "content": "file text"}]
    assert turns[2][1][-1] == {"role": "assistant", "content": "done"}
    # Fewer steps than the trajectory has: spread over it, first and last included.
    assert [label for label, _ in bench.trajectory_turns(trajectory, steps=2)] \
        == ["step 3", "step 5"]
    assert [label for label, _ in bench.trajectory_turns(trajectory, steps=1)] == ["step 5"]
    assert bench.trajectory_turns({"steps": []}, steps=6) == []


def test_builtin_turns_end_where_the_model_writes():
    turns = bench.builtin_turns()
    assert [label for label, _ in turns] == ["write", "edit", "explain"]
    for _, messages in turns:
        assert messages[0]["role"] == "system" and messages[1]["role"] == "user"
        assert messages[-1]["role"] in ("tool", "user")
    assert "def " in turns[0][1][-1]["content"]          # the module it was shown


def test_draft_counts_sum_a_round_histogram():
    # Width 3: two rounds accepted none, one accepted all three; width 1: one accepted.
    assert bench.draft_counts({3: [2, 0, 0, 1], 1: [0, 1]}) == (4, 10)
    assert bench.draft_counts({}) == (0, 0)
