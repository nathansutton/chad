"""Terminal UI for chad — the part that makes it feel like Claude Code.

Features that close the gap with Claude Code's UX:
  * shift-tab cycles permission modes:
      normal -> auto-accept edits -> yolo -> plan mode
  * type-ahead message queue: keep typing while the agent works; messages run in order
  * ctrl-c interrupts the running turn (stops generation) without killing the session
  * inline y/n approval for mutating tools in normal mode
  * a live status line: model, mode, queued count, context usage

Rendering model (this is why copy/paste and scrolling work like a normal terminal):
the transcript is printed straight into the terminal's *normal* scrollback as ANSI
text — there is no alternate screen and no mouse capture. Only the status line and
the input box live in a small prompt_toolkit region pinned at the bottom
(`full_screen=False`), and background output is routed above it via `patch_stdout`.
Because the app never grabs the mouse or switches to the alt screen, the terminal's
own text selection (copy/paste) and scrollback behave exactly as they do at a shell.

Architecture: the agent loop runs on a background worker thread pulling from a
message queue; the prompt_toolkit Application owns the input/status on the asyncio
loop. The agent's I/O is injected (emit/confirm/should_stop callbacks) so the same
Agent code drives both this TUI and the plain REPL. Emitted fragments are buffered
and flushed to stdout on a UI-loop refresher (~20 Hz) so a fast token stream doesn't
trigger a redraw per token.
"""

import asyncio
import json
import logging
import os
import re
import sys
import threading
import time
from collections import deque
from typing import TYPE_CHECKING, Callable, Optional, Protocol

log = logging.getLogger("chad.tui")

from prompt_toolkit.application import Application
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.filters import Condition, has_focus
from prompt_toolkit.history import FileHistory, InMemoryHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import Float, FloatContainer, HSplit, Layout, Window
from prompt_toolkit.layout.containers import ConditionalContainer
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.layout.dimension import Dimension
from prompt_toolkit.layout.menus import CompletionsMenu
from prompt_toolkit.patch_stdout import patch_stdout
from prompt_toolkit.styles import Style
from prompt_toolkit.widgets import TextArea

from . import config, guardrails
from .agent import INIT_RELOAD_NOTICE, MODE_LABEL, Agent, init_prompt, init_target
from .base_engine import BaseEngine, KVCheckpointRef
from .ignore import IGNORE_DIRS
from .prompt import instructions_notice
from .render import (
    C_RST,
    C_YEL,
    _emit_diff,
    ansi_fragment,
    banner,
    confirm_preview,
    render_passthrough,
)

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

# Styling for the pinned bottom region only (status line + input). The transcript
# above is plain ANSI (see _ansi_for), so it lives in normal terminal scrollback.
_STYLE = Style.from_dict({
    "spinner": "#8fce8f bold",
    "idle": "#6b6b6b",
    "user": "#d7a86e bold",
    "status.normal": "reverse",
    "status.auto": "bg:#3a5f3a #ffffff",
    "status.yolo": "bg:#6f2a2a #ffffff",
    "status.plan": "bg:#3a3a6f #ffffff",
    "confirm": "bg:#6f5a2a #ffffff",
    "confirm.title": "#d7a86e bold",
    "confirm.body": "#e8e8e8",
    "confirm.danger": "#ff8787 bold",
    "todo.done": "#6b8f6b",
    "todo.cur": "#d7a86e bold",
    "todo.pending": "#8a8a8a",
    "todo.summary": "#8a8a8a",
    "rec": "#ff8787 bold",
})

MODE_STYLE = {"normal": "status.normal", "auto": "status.auto", "yolo": "status.yolo",
              "plan": "status.plan"}

# The approval panel's body is bounded so a giant heredoc can't swallow the screen,
# but generously enough that the thing you're approving is actually readable — the
# whole point is that a one-line clipped preview means approving blind.
_CONFIRM_MAX_LINES = 10
_CONFIRM_MAX_CHARS = 600
# Ctrl-c also interrupts a turn, so a second press meant to make sure the turn
# stopped must not close chad. Two presses this close together are deliberate.
_QUIT_WINDOW_S = 2.0
# How long a quit waits for the running turn to stop and save before closing anyway.
_QUIT_SAVE_WAIT_S = 5.0
# How long a confirm must be on screen before y/n count. Long enough that the key
# already on its way down when the panel appeared cannot answer it.
_CONFIRM_GRACE_S = 0.4


def _confirm_body_lines(name: str, args) -> list:
    """The approval preview as real lines, bounded in both directions. Unlike the
    status line (one row, newlines flattened), this keeps a bash command's structure —
    pipes, &&-chains and heredocs read as written."""
    lines = confirm_preview(name, args).splitlines() or [""]
    extra = len(lines) - _CONFIRM_MAX_LINES
    if extra > 0:
        lines = lines[:_CONFIRM_MAX_LINES] + [f"… (+{extra} more lines)"]
    out, budget = [], _CONFIRM_MAX_CHARS
    for ln in lines:
        if budget <= 0:
            out.append("…")
            break
        out.append(ln[:budget])
        budget -= len(ln)
    return out


def _confirm_title(name: str) -> str:
    """What the model is asking to do, named in plain words — 'bash' alone doesn't
    tell you a shell command is about to run on your machine."""
    if name == "bash":
        return "run a terminal command"
    if name.startswith("mcp__"):
        return f"call the MCP tool {name[len('mcp__'):]}"
    return {"write": "write a file",
            "edit": "edit a file"}.get(name, f"run {name}")


# Spinner frames + the gerund shown next to it, keyed off the latest activity.
_SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
_PHASE_VERB = {"Read": "Reading", "Edit": "Editing", "Write": "Writing", "Run": "Running",
               "Search": "Searching", "Find": "Searching", "Plan": "Planning",
               "Overview": "Reading", "View": "Reading", "Refs": "Searching",
               "Task": "Delegating"}

# A one-cell state glyph coupled to the activity verb, so the indicator carries phase at
# a glance (the spinner braille is the *motion*; this is the *identity*). Matched on a
# verb prefix; prefill/compaction labels and anything unknown fall back to a neutral dot.
_PHASE_GLYPH = {"Thinking": "✶", "Planning": "✶", "Responding": "◆", "Reading": "◇",
                "Editing": "✎", "Writing": "✎", "Running": "▸", "Searching": "⌕"}


def _phase_glyph(phase: str) -> str:
    g = _PHASE_GLYPH.get(phase)
    if g:
        return g
    low = phase.lower()
    if "prefill" in low or "compact" in low:
        return "⋯"
    return "•"


def _kfmt(n: int) -> str:
    """Compact token count for the status line: 8200 → "8.2k", <1000 → "900"."""
    if n < 1000:
        return str(n)
    return f"{n / 1000:.1f}k"


# ---------------------------------------------------------------------------
# Pinned todo panel. Pure helpers so the collapse/glyph logic is
# unit-testable without constructing a prompt_toolkit layout; the TUI wraps the rows in
# styled fragments. `write_todos` items are {content, status} dicts.
# ---------------------------------------------------------------------------

_TODO_GLYPH = {"completed": "✓", "in_progress": "▸", "pending": "·"}
_TODO_STYLE = {"completed": "class:todo.done", "in_progress": "class:todo.cur",
               "pending": "class:todo.pending", "summary": "class:todo.summary"}


def _clip(s: str, n: int) -> str:
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[: n - 1] + "…"


def _todo_status(t) -> str:
    return t.get("status", "pending") if isinstance(t, dict) else "pending"


def _todo_panel_rows(todos, max_items: int = 8):
    """Rows to pin above the status line: `[(kind, text)]`. Empty list → hidden.
    A long list (> max_items) collapses to one summary row (`3/7 done  ▸ current…`);
    otherwise one glyphed row per item (✓ done / ▸ current / · pending)."""
    if not todos:
        return []
    total = len(todos)
    done = sum(1 for t in todos if _todo_status(t) == "completed")
    if total > max_items:
        cur = next((t.get("content", "") for t in todos
                    if isinstance(t, dict) and _todo_status(t) == "in_progress"), "")
        if not cur:
            cur = next((t.get("content", "") for t in todos
                        if isinstance(t, dict) and _todo_status(t) == "pending"), "")
        label = f"{done}/{total} done"
        if cur:
            label += f"  ▸ {_clip(cur, 56)}"
        return [("summary", label)]
    rows = []
    for t in todos:
        st = _todo_status(t)
        content = t.get("content", "") if isinstance(t, dict) else str(t)
        rows.append((st, f"{_TODO_GLYPH.get(st, '·')} {content}"))
    return rows


# ---------------------------------------------------------------------------
# Input completion. The completer wiring is thin; all the logic
# lives in these pure helpers so it is unit-testable (prompt_toolkit Completers are
# awkward to drive in a test — the completer/menu wiring is verified manually).
# ---------------------------------------------------------------------------

# (command, one-line description) for the `/` menu — mirrors _on_accept + /help.
SLASH_COMMANDS = [
    ("/help", "commands & keybindings"),
    ("/init", "analyze the project, write CLAUDE.md"),
    ("/skills", "list installed Agent Skills (run one with /<name>)"),
    ("/mcp", "MCP server status"),
    ("/mcp trust", "trust this project's .mcp.json servers"),
    ("/mcp login", "authenticate an MCP server (OAuth)"),
    ("/compact", "reclaim context now"),
    ("/ctx", "where the context window is going, in tokens"),
    ("/undo", "revert files to the last edit checkpoint"),
    ("/restore", "list edit checkpoints; /restore <hash> reverts to one"),
    ("/resume", "list recent sessions; /resume <n> forks one"),
    ("/reset", "clear the conversation + KV cache"),
    ("/clear", "clear the conversation + KV cache"),
    ("/model", "show model + context window"),
    ("/mode", "cycle permission mode"),
    ("/speech", "toggle voice mode — all-local STT (Parakeet-on-MLX) + TTS (say)"),
    ("/accept", "accept a pending plan and implement it"),
    ("/exit", "quit chad"),
    ("/quit", "quit chad"),
]


def _skills_mod():
    """Lazy import of the skills module (keeps TUI import cost off the startup path)."""
    from . import skills
    return skills


def slash_matches(text: str):
    """`[(cmd, desc)]` whose command starts with the typed line. Only fires for a
    single-line input that starts with `/`; once the text runs past a known command
    (an arg is being typed, e.g. `/mcp login foo`) nothing matches, so completion stops.

    Installed Agent Skills are appended as `/name` rows. This menu is chad's ONLY skill
    discovery surface — nothing about skills reaches the model until the user picks one
    — so the descriptions have to be here, where they cost nothing, rather than in the
    system prompt, where all of them together cost 60% of it."""
    if "\n" in text or not text.startswith("/"):
        return []
    try:
        skill_rows = _skills_mod().slash_commands()
    except Exception:  # noqa: BLE001 - a broken skills dir must not kill completion
        skill_rows = []
    # Builtins first and they win a tie: a skill named `model` must never shadow /model.
    builtin = {c for c, _ in SLASH_COMMANDS}
    rows = SLASH_COMMANDS + [r for r in skill_rows if r[0] not in builtin]
    return [(c, d) for (c, d) in rows if c.startswith(text)]


def _recent_plans(limit: int = 5) -> list[str]:
    """The newest markdown files in ./plans, by modification time, as relative paths."""
    try:
        names = [n for n in os.listdir("plans")
                 if n.endswith(".md") and n != "README.md"]
    except OSError:
        return []
    paths = [os.path.join("plans", n) for n in names]
    paths.sort(key=os.path.getmtime, reverse=True)
    return paths[:limit]


def at_path_token(text_before_cursor: str) -> Optional[str]:
    """The `@`-path fragment under the cursor (text AFTER the `@`), or None when the
    cursor isn't in an `@`-token. The token is the last whitespace-delimited chunk."""
    if not text_before_cursor or "@" not in text_before_cursor:
        return None
    frag = re.split(r"\s", text_before_cursor)[-1]
    if not frag.startswith("@"):
        return None
    return frag[1:]


def path_matches(fragment: str, cwd: Optional[str] = None):
    """Filesystem completions for an `@`-path `fragment` (text after `@`). Directories
    get a trailing `/`; `IGNORE_DIRS` are skipped; dotfiles are hidden until a leading
    dot is typed. Returns sorted display strings (the path, without the leading `@`)."""
    base = cwd or os.getcwd()
    dirname, partial = os.path.split(fragment or "")
    listdir = dirname if os.path.isabs(dirname) else os.path.join(base, dirname)
    try:
        entries = os.listdir(listdir or ".")
    except OSError:
        return []
    out = []
    for name in entries:
        if name in IGNORE_DIRS or not name.startswith(partial):
            continue
        if not partial and name.startswith("."):
            continue
        disp = os.path.join(dirname, name) if dirname else name
        if os.path.isdir(os.path.join(listdir, name)):
            disp += "/"
        out.append(disp)
    return sorted(out)


class _ChadCompleter(Completer):
    """Slash-command menu at line start + `@`-path filesystem completion. Thin wrapper
    over the pure helpers above; keeps ⏎-submits/multiline editing untouched."""

    def get_completions(self, document, complete_event):
        text = document.text_before_cursor
        for cmd, desc in slash_matches(text):
            yield Completion(cmd, start_position=-len(text), display=cmd, display_meta=desc)
        if text.startswith("/"):
            return
        frag = at_path_token(text)
        if frag is not None:
            for disp in path_matches(frag):
                yield Completion(disp, start_position=-len(frag), display=disp)


def _make_history():
    """Persistent input history: `FileHistory` at ~/.chad/history (mode 0600 — it can
    hold typed paths/snippets, like the session store), or `InMemoryHistory` when local
    traces are not opted in (see config.traces_enabled). Falls back to in-memory on any
    filesystem error."""
    if not config.traces_enabled():
        return InMemoryHistory()
    path = os.path.expanduser("~/.chad/history")
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if not os.path.exists(path):
            os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600))
        else:
            os.chmod(path, 0o600)
        return FileHistory(path)
    except OSError:
        return InMemoryHistory()


# ---------------------------------------------------------------------------
# Voice mode's collaborators, as the TUI drives them. The chad.speech module is the
# production _SpeechModule (imported on first /speech, so a non-speech session never
# loads it), and its Recorder and Speaker are the production mic and TTS player.
# ---------------------------------------------------------------------------

class _Recorder(Protocol):
    PRE_ROLL_S: float

    @property
    def recording(self) -> bool: ...

    @property
    def take_full(self) -> bool: ...

    def open_stream(self) -> None: ...

    def start(self) -> None: ...

    def stop(self) -> "NDArray[np.float32]": ...

    def cancel(self) -> None: ...

    def close(self) -> None: ...


class _Speaker(Protocol):
    def speak(self, text: str) -> None: ...

    def stop(self) -> None: ...


class _SpeechModule(Protocol):
    MAX_TAKE_S: int

    def available(self) -> tuple[bool, str]: ...

    def tts_status(self) -> tuple[bool, str]: ...

    def stt_status(self) -> tuple[bool, str]: ...

    def stt_model(self) -> str: ...

    def load_remaps(self) -> dict[str, str]: ...

    def remap_path(self) -> str: ...

    def model_cached(self) -> bool: ...

    def release_model(self) -> bool: ...

    def transcribe(self, audio: "NDArray[np.float32]") -> str: ...


class TUI:
    def __init__(self, engine: BaseEngine, ctx_limit: int, mode: str = "normal",
                 thinking: bool = True, max_chars: int = 400_000, resume: list = None,
                 ctx_window: int = None, finalize=None, ctx_limit_fn=None,
                 native_ctx: int = None,
                 describe_load_error: Optional[Callable[[Exception], list[str]]] = None,
                 speech: Optional[_SpeechModule] = None,
                 recorder: Optional[_Recorder] = None, speaker: Optional[_Speaker] = None,
                 resume_kv: Optional[KVCheckpointRef] = None,
                 resume_meta: Optional[dict] = None):
        self.engine = engine
        self.ctx_limit = ctx_limit
        self._ctx_limit_fn = ctx_limit_fn  # live per-turn recheck
        self.ctx_window = ctx_window or ctx_limit  # window shown in the banner
        # The model's native window, kept only to say so when the RAM governor is what
        # actually sets the session's window. Naming both is the honest form: "103k" alone
        # looks like a small model, "262k" alone is a number the run can never reach.
        self.native_ctx = native_ctx
        self.thinking = thinking
        self._resume = resume

        # Background model load (plan: instant startup). When `finalize` is given the
        # weights load on a worker thread while the banner + input are already on screen;
        # `_model_ready` gates the turn worker until they're in, `_load_error` records a
        # load failure so a queued turn reports it instead of hanging. With no finalize
        # (tests, or an already-loaded engine) the model is ready immediately.
        self._finalize = finalize
        self._model_ready = threading.Event()
        self._load_error = None
        self._describe_load_error = describe_load_error
        if finalize is None:
            self._model_ready.set()

        self._pending = []                 # ANSI chunks awaiting flush to stdout
        self._todos = []                   # live write_todos list for the pinned panel
        self._lock = threading.Lock()
        self._queue = deque()              # user messages awaiting the worker
        self._steer_queue = deque()        # mid-run steering awaiting the agent's drain
        self._quit_armed_at = 0.0          # when ctrl-c on an empty prompt last asked to quit
        self._quit_save_wait_s = _QUIT_SAVE_WAIT_S
        self._reset_wait_s = 10.0          # how long /reset waits for a running turn to stop
        self._wake = threading.Event()     # signal the worker that work/queue changed
        self._shutdown = False
        self._busy = False
        self._cur_prompt_tokens = 0        # last rendered prompt size (context gauge)
        self._tick = 0                     # animation frame counter (spinner)
        self._dirty = False                # something the status line shows changed
        self._yolo_noticed = False         # the unconfined-yolo notice was shown
        self._phase = "Thinking"           # current activity verb shown by the spinner
        # Live activity readouts for the bottom status line. Reset per
        # turn in _worker; updated by the agent's gen/prefill emits. Display-only.
        self._turn_start = 0.0             # time.monotonic() at turn start (elapsed timer)
        self._gen_tokens = 0               # ↓ generated this step (live)
        self._prefilled = 0                # ↑ tokens prefilled so far (live)
        self._prefill_total = 0            # total tokens in the active prefill (for %)
        self._think_capped = 0             # soft think-cap firings this turn

        # interrupt + confirmation plumbing between UI and worker threads
        self._interrupt = threading.Event()
        self._confirm_req: Optional[tuple] = None  # (name, args) awaiting a y/n answer
        self._confirm_event = threading.Event()
        self._confirm_answer = False
        self._confirm_shown_at = 0.0

        self.agent = Agent(
            engine, ctx_limit=ctx_limit, mode=mode, thinking=thinking,
            emit=self._emit, confirm=self._confirm, should_stop=self._interrupt.is_set,
            drain_steering=self._drain_steering,
            resume=resume, persist=True, ctx_limit_fn=ctx_limit_fn, resume_kv=resume_kv,
            resume_meta=resume_meta,
        )

        # Plan-mode handoff state. After a plan-mode turn writes a plan file,
        # `_pending_plan` holds its path and the user can steer (type) or accept
        # (ctrl-g / `/accept`). The accepted implementation session inherits the
        # session's baseline permission mode (the mode chad was launched in; normal when
        # that was plan).
        self._pending_plan = None
        self._base_mode = self.agent.mode if self.agent.mode != "plan" else "normal"
        # Governor handoff: after a turn hard-stops on its budget, holds the
        # deterministic progress note. The next typed message relaunches a FRESH turn
        # (cleared context) seeded with the note — shedding the ramble + huge prefill.
        self._pending_budget_note = None
        # Sessions last shown by a bare `/resume` (so `/resume <n>` maps a number to a
        # session without re-listing / a race with new saves).
        self._resume_list = []

        # Voice mode (/speech): push-to-talk dictation + spoken replies, all
        # on-device (speech.py). Off by default and lazily constructed — the
        # audio deps are an optional extra, so a non-speech session never
        # imports them. `_speech_phase` drives the status-line indicator:
        # "" | "recording" | "transcribing".
        # The speech module, TTS player and mic stay None until the first /speech
        # unless the caller passed its own.
        self.speech_on = False
        self._speech = speech
        self._speaker = speaker
        self._recorder = recorder
        self._speech_phase = ""
        # Mirrored off speech.MAX_TAKE_S at enable so the per-frame status
        # render never imports the speech module.
        self._speech_max_s = 0

        # Multiline input that auto-grows up to 8 rows. Enter submits; alt-enter
        # (or ctrl-j) inserts a newline; pasted text keeps its newlines.
        self.input = TextArea(
            height=Dimension(min=1, max=8), multiline=True, wrap_lines=True,
            prompt="» ", style="class:user", history=_make_history(),
            accept_handler=self._on_accept,
            completer=_ChadCompleter(), complete_while_typing=True,
        )
        self.status = Window(
            content=FormattedTextControl(self._status_fragments), height=1,
        )
        # A pinned todo checklist above the status line. Hidden when
        # empty; `dont_extend_height` so it takes exactly its row count — no blank rows.
        self.todo_panel = ConditionalContainer(
            Window(content=FormattedTextControl(self._todo_fragments),
                   dont_extend_height=True),
            filter=Condition(lambda: bool(_todo_panel_rows(self._todos))),
        )
        # The approval panel: shown ONLY while a confirm is pending, directly above the
        # status line. It exists because the status line is one row — a multi-line bash
        # command flattened into it is unreadable, and approving what you can't read is
        # not approving. wrap_lines so a long command wraps instead of being clipped.
        self.confirm_panel = ConditionalContainer(
            Window(content=FormattedTextControl(self._confirm_fragments),
                   dont_extend_height=True, wrap_lines=True),
            filter=Condition(lambda: self._confirm_req is not None),
        )
        # Only the todo panel + status line + input are owned by prompt_toolkit; the
        # transcript is printed above this region into the terminal's normal scrollback.
        # A FloatContainer hosts the `/` + `@` completion menu.
        root = FloatContainer(
            HSplit([self.todo_panel, self.confirm_panel, self.status, self.input]),
            floats=[Float(xcursor=True, ycursor=True,
                          content=CompletionsMenu(max_height=8, scroll_offset=1))],
        )
        self.app = Application(
            layout=Layout(root, focused_element=self.input),
            key_bindings=self._bindings(),
            style=_STYLE,
            full_screen=False,
            mouse_support=False,
        )

    # -- agent I/O callbacks (called from the worker thread) --------------

    def _emit(self, kind: str, text: str):
        self._apply_emit(kind, text)
        # Marked after the state lands, never before: the refresher clears the mark and
        # then redraws, so an early mark could buy a frame that still shows the old state.
        self._dirty = True

    def _apply_emit(self, kind: str, text: str):
        # Map activity to the spinner verb, then queue the transcript fragment (if any).
        if kind == "think":
            self._phase = "Thinking"
        elif kind == "status":  # explicit activity verb from the agent (no transcript)
            self._phase = text
            return
        elif kind == "ctx":     # live prompt-size gauge for the status line
            try:
                self._cur_prompt_tokens = int(text)
            except ValueError:
                pass
            return
        elif kind == "gen":     # live ↓ generated-token count (no transcript)
            try:
                self._gen_tokens = int(text)
            except ValueError:
                pass
            return
        elif kind == "prefill":  # live ↑ prefill progress as "done/total" (no transcript)
            try:
                done, total = text.split("/", 1)
                self._prefilled = int(done)
                self._prefill_total = int(total)
            except (ValueError, IndexError):
                pass
            return
        elif kind == "thinkcap":  # soft think-cap fired this turn (no transcript)
            try:
                self._think_capped = int(text)
            except ValueError:
                pass
            return
        elif kind == "todos":   # write_todos payload for the pinned panel (no transcript)
            try:
                self._todos = json.loads(text)
            except (ValueError, TypeError):
                self._todos = []
            return
        elif kind == "stream":
            self._phase = "Responding"
        elif kind == "tool":
            self._phase = _PHASE_VERB.get(text.split(" ", 1)[0], "Working")
        frag = self._ansi_for(kind, text)
        if frag:
            with self._lock:
                self._pending.append(frag)

    def _ansi_for(self, kind: str, text: str) -> str:
        # Transcript fragments as raw ANSI for the terminal scrollback. Prose is
        # left at the terminal's default foreground (near-white); reasoning is dim.
        if kind == "stream":  # DIVERGES from the REPL: raw here, green-wrapped there.
            return text
        if kind == "user":  # DIVERGES from the REPL: multi-line here, single-line there.
            return self._user_ansi(text)
        frag = ansi_fragment(kind, text)
        return frag if frag is not None else ""  # 'stat'/unknowns drop from the UI

    @staticmethod
    def _user_ansi(text: str) -> str:
        # Render a (possibly multiline) user message with the prompt marker on the
        # first line and aligned continuation on the rest.
        lines = text.split("\n")
        out = f"\n{C_YEL}» {lines[0]}{C_RST}\n"
        out += "".join(f"{C_YEL}  {ln}{C_RST}\n" for ln in lines[1:])
        return out

    def _drain_steering(self):
        """Hand queued mid-run steering to the agent (called from the worker thread
        between steps — see agent.py's drain point). deque.popleft is atomic, so the
        UI thread can keep appending while this drains; FIFO order is preserved."""
        out = []
        while self._steer_queue:
            try:
                out.append(self._steer_queue.popleft())
            except IndexError:  # lost a race with another drain — queue is empty
                break
        return out

    def _requeue_leftover_steers(self):
        """A steer with no running turn left to redirect (typed in the turn's last
        moments, during a `!cmd` passthrough, or in the instant between the final
        drain and `_busy` flipping false) must not vanish silently: fall back to
        type-ahead — it runs as the next turn, like before this feature."""
        while self._steer_queue:
            try:
                self._queue.append(self._steer_queue.popleft())
            except IndexError:
                break
            self._dirty = True  # steer:N on the status line became queued:N

    def _confirm(self, name, args) -> bool:
        # Block the worker until the user answers y/n in the UI.
        if self._interrupt.is_set():
            return False
        self._confirm_answer = False
        self._confirm_event.clear()
        self._confirm_req = (name, args)
        self._confirm_shown_at = time.monotonic()
        self.app.invalidate()
        while not self._confirm_event.wait(timeout=0.1):
            if self._shutdown or self._interrupt.is_set():
                self._confirm_req = None
                return False
        self._confirm_req = None
        return self._confirm_answer

    def _show_full_confirm(self):
        if not self._confirm_req:
            return
        name, args = self._confirm_req
        self._emit("info", f"  full {name} awaiting approval:")
        if name == "edit":
            _emit_diff(self._emit, str(args.get("old", "")), str(args.get("new", "")),
                       max_lines=2000, filename=str(args.get("path", "")))
            return
        for ln in confirm_preview(name, args, full=True).splitlines():
            self._emit("muted", "    " + ln)

    # -- UI rendering ----------------------------------------------------

    def _confirm_fragments(self):
        """The body of the pending approval, rendered above the status line: a header
        naming what will happen, then the full preview on its own lines."""
        if not self._confirm_req:
            return []
        name, args = self._confirm_req
        frags = [("class:confirm.title", f" ⏵ chad wants to {_confirm_title(name)}:")]
        for ln in _confirm_body_lines(name, args):
            frags += [("", "\n"), ("class:confirm.body", "   " + ln)]
        # Same screen the agent-side seatbelt uses (agent._confirm), surfaced here so the
        # warning sits next to the command instead of scrolling past in the transcript.
        if (name == "bash" and isinstance(args, dict)
                and guardrails.is_destructive_bash(str(args.get("command", "")))):
            frags += [("", "\n"),
                      ("class:confirm.danger", " ⚠ looks destructive — review carefully")]
        return frags

    def _status_fragments(self):
        if self._confirm_req:
            name, _ = self._confirm_req
            # The command itself lives in the confirm panel above (multi-line, readable);
            # this row is just the question and the keys.
            if self.input.text:
                return [("class:confirm",
                         f" approve {name}?  send or clear your text first, "
                         f"then y / n  (esc denies) ")]
            return [("class:confirm",
                     f" approve {name}?  [y]es  [n]o  [v]iew all  (esc denies) ")]
        mode = self.agent.mode
        pct = int(100 * self._cur_prompt_tokens / self.ctx_limit) if self.ctx_limit else 0
        qn = len(self._queue)
        # Left: an animated activity indicator, reversing the old "verb only"
        # choice for THIS live line only (session.log still carries the rate diagnostics):
        # a state glyph + the verb, then the two numbers that are reassurance not noise —
        # elapsed seconds and ↑prefilled/↓generated counts — plus an advancing % while a
        # big prefill streams (the silent gap this is meant to make legible).
        if not self._model_ready.is_set():
            # Startup: weights still loading on the background thread. Show a live spinner
            # so the pinned line reads as "working", not hung, while you type ahead.
            frame = _SPINNER[(self._tick // 2) % len(_SPINNER)]
            label = self.engine.model_id.split("/")[-1]
            # A first start's conversion says what it is doing and how far along.
            note = getattr(self.engine, "load_note", "")
            if note:
                label = f"{label} · {note}"
            hint = "type ahead — runs when ready" if not qn else f"queued:{qn} — runs when ready"
            left = [("class:spinner", f" {frame} loading {label}…  "),
                    ("class:idle", f"{hint} ")]
            return left
        if self._busy:
            frame = _SPINNER[(self._tick // 2) % len(_SPINNER)]
            glyph = _phase_glyph(self._phase)
            elapsed = int(time.monotonic() - self._turn_start) if self._turn_start else 0
            prog = ""
            if self._prefill_total and self._gen_tokens == 0:  # still prefilling this step
                prog = f"{int(100 * self._prefilled / self._prefill_total)}%  "
            # ✂N: the adaptive soft think-cap trimmed N over-long reasoning runs
            # this turn. Shown only when it actually fired — the cap is off by default, so the
            # default line is byte-identical to before.
            cap = f"✂{self._think_capped} · " if self._think_capped else ""
            left = [("class:spinner", f" {frame} {glyph} {self._phase}…  "),
                    ("class:idle", f"{prog}{elapsed}s · ↑{_kfmt(self._prefilled)} "
                                   f"↓{_kfmt(self._gen_tokens)} · {cap}ctrl-c ")]
        elif self._load_error:
            left = [("class:confirm", " model did not load — /exit and see the message above ")]
        else:
            left = [("class:idle", f" {_phase_glyph(self._phase)} ready ")]
        # Voice indicator ahead of everything: while the mic is open the user
        # must be able to see it (an open mic you can't see is a bug, not a feature).
        if self._speech_phase == "recording":
            # A capped take is still recording (the mic is honestly open) but no
            # longer growing — say which, or the user thinks they're being heard.
            if self._recorder is not None and self._recorder.take_full:
                left = [("class:rec", f" ● rec — max length ({self._speech_max_s}s) "
                                      f"reached · ctrl-t transcribes ")] + left
            else:
                left = [("class:rec", " ● rec — ctrl-t transcribes · esc discards ")] + left
        elif self._speech_phase == "transcribing":
            frame = _SPINNER[(self._tick // 2) % len(_SPINNER)]
            left = [("class:spinner", f" {frame} transcribing…  ")] + left
        # Model id lives in the startup banner now — no need to repeat it every frame.
        bits = [
            f" {MODE_LABEL[mode]} (shift-tab) ",
            f" ctx {pct}% ",
        ]
        # The warm-capture contract: while speech mode is on the mic is open
        # (feeding the pre-roll ring) even when not recording — say so, always.
        if self.speech_on:
            bits.append(" mic open (ctrl-t) ")
        if qn:
            bits.append(f" queued:{qn} ")
        sn = len(self._steer_queue)
        if sn:
            bits.append(f" steer:{sn} ")
        return left + [("class:" + MODE_STYLE[mode], "".join(bits))]

    def _todo_fragments(self):
        # prompt_toolkit fragments for the pinned todo panel; one styled row per line.
        frags = []
        for i, (kind, text) in enumerate(_todo_panel_rows(self._todos)):
            if i:
                frags.append(("", "\n"))
            frags.append((_TODO_STYLE.get(kind, "class:todo.pending"), " " + text))
        return frags

    def _flush(self):
        # Runs on the UI loop (refresher). Under patch_stdout this writes the
        # buffered transcript above the pinned input/status region. Coalescing here
        # caps redraws at the refresher rate regardless of token throughput.
        #
        # Critically we do NOT call sys.stdout.flush(): StdoutProxy holds back any
        # text after the last newline, because a partial (newline-less) line would
        # be overwritten by the redraw of the pinned input/status region. Forcing a
        # flush pushes that partial line out and it gets clobbered — which is why an
        # un-flushed stream looked garbled. So we write whole lines as they settle
        # and let the worker emit a trailing newline at turn end (see _worker) to
        # commit the final line.
        with self._lock:
            if not self._pending:
                return
            chunk = "".join(self._pending)
            self._pending.clear()
        sys.stdout.write(chunk)

    async def _refresher(self, interval: float = 0.05):
        while not self._shutdown:
            self._flush()
            if self._busy:
                self._tick += 1
            # An idle prompt redraws only when something on it changed. A running turn
            # stays live for its spinner and elapsed timer, and so does an open mic take:
            # the recorder flips `take_full` on the audio thread with nothing to hook.
            if self._busy or self._dirty or self._speech_phase == "recording":
                self._dirty = False
                self.app.invalidate()
            await asyncio.sleep(interval)

    # -- key bindings ----------------------------------------------------

    def _bindings(self):
        kb = KeyBindings()
        confirming = Condition(lambda: self._confirm_req is not None)
        busy = Condition(lambda: self._busy)
        in_input = has_focus(self.input)
        # An approval must be a deliberate keypress. While text is being typed, y and n
        # are letters in a sentence; and a panel that appeared under the user's fingers
        # has not been read yet.
        input_empty = Condition(lambda: not self.input.text)
        answering = confirming & input_empty
        has_text = Condition(lambda: bool(self.input.text.strip()))

        # Enter submits (eager, so it beats the multiline buffer's newline insert);
        # alt-enter and ctrl-j insert a literal newline for multiline prompts. Text typed
        # while a confirm is pending can still be sent: a confirm only exists mid-turn,
        # so it goes to the steering queue rather than starting a turn.
        @kb.add("enter", filter=in_input & (~confirming | has_text), eager=True)
        def _(event):
            self.input.buffer.validate_and_handle()

        @kb.add("escape", "enter", filter=in_input)
        @kb.add("c-j", filter=in_input)
        def _(event):
            self.input.buffer.insert_text("\n")

        @kb.add("s-tab", filter=~confirming)
        def _(event):
            self.agent.cycle_mode()
            self._after_mode_change()
            event.app.invalidate()

        # ctrl-g accepts a pending plan (clear context + start implementing) when the
        # input is empty; a one-keystroke alternative to typing /accept.
        pending = Condition(lambda: self._pending_plan is not None)
        @kb.add("c-g", filter=in_input & pending)
        def _(event):
            self._accept_plan()
            event.app.invalidate()

        # eager=True so y/n answer the prompt instead of being typed into the input box;
        # inside the grace period the key is still consumed, it just doesn't count.
        @kb.add("y", filter=answering, eager=True)
        @kb.add("Y", filter=answering, eager=True)
        def _(event):
            if time.monotonic() - self._confirm_shown_at < _CONFIRM_GRACE_S:
                return
            self._confirm_answer = True
            self._confirm_event.set()

        @kb.add("n", filter=answering, eager=True)
        @kb.add("N", filter=answering, eager=True)
        def _(event):
            if time.monotonic() - self._confirm_shown_at < _CONFIRM_GRACE_S:
                return
            self._confirm_answer = False
            self._confirm_event.set()

        # v prints everything the panel had to cut, into the scrollback above it. The
        # confirm stays pending: reading is not answering.
        @kb.add("v", filter=answering, eager=True)
        @kb.add("V", filter=answering, eager=True)
        def _(event):
            self._show_full_confirm()
            event.app.invalidate()

        # Denying by accident is the safe direction, so esc denies whatever is typed.
        @kb.add("escape", filter=confirming, eager=True)
        def _(event):
            self._confirm_answer = False
            self._confirm_event.set()

        # ctrl-t push-to-talk: first press opens the mic, second press stops and
        # transcribes into the input box — the transcript is REVIEWED text, not a
        # submitted message; Enter still sends it. (Overrides emacs transpose-chars,
        # which nobody will miss.) Active only while /speech is on.
        speech_on = Condition(lambda: self.speech_on)
        @kb.add("c-t", filter=speech_on & ~confirming)
        def _(event):
            self._toggle_recording()
            event.app.invalidate()

        # esc during a take discards it without transcribing (Hex parity): a
        # mistaken recording shouldn't cost a decode + a cleanup of the input
        # box. ~confirming keeps the confirm-deny esc first; eager so it beats
        # the non-eager esc=interrupt binding below while the mic is live.
        rec_active = Condition(lambda: self._speech_phase == "recording")
        @kb.add("escape", filter=rec_active & ~confirming, eager=True)
        def _(event):
            self._recorder.cancel()
            self._speech_phase = ""
            self._emit("info", "recording discarded.")
            event.app.invalidate()

        @kb.add("c-c")
        def _(event):
            if self._speaker:
                self._speaker.stop()  # ctrl-c also silences a reply mid-sentence
            if self._busy or self._confirm_req:
                self._interrupt.set()
                self._confirm_event.set()  # unblock a pending confirm as a denial
                self._emit("info", "  [interrupting…]")
            elif self.input.text.strip():
                self.input.buffer.reset(append_to_history=True)
            else:
                now = time.monotonic()
                if now - self._quit_armed_at <= _QUIT_WINDOW_S:
                    self._shutdown_app(event)
                else:
                    self._quit_armed_at = now
                    self._emit("info", "press ctrl-c again to quit (ctrl-d quits at once)")

        # Escape hard-interrupts a running turn (parity with ctrl-c and Claude Code)
        # so you can stop a trace and steer immediately instead of queueing behind it.
        # Not eager: prompt_toolkit still disambiguates the escape,enter newline combo
        # and meta/alt sequences by the flush timeout. A pending confirm is handled by
        # the eager escape=deny binding above, so this only fires mid-turn.
        @kb.add("escape", filter=busy & ~confirming)
        def _(event):
            self._interrupt.set()
            self._emit("info", "  [interrupting…]")

        @kb.add("c-d")
        def _(event):
            self._shutdown_app(event)

        return kb

    def _shutdown_app(self, event):
        self._request_quit()

    def _request_quit(self):
        """Quit. If a turn is running, stop it and wait for the worker to save the
        conversation first: the worker is a daemon thread, so closing the app under it
        ends the process with the turn unsaved."""
        if self._speaker:
            self._speaker.stop()
        if self._recorder:
            self._recorder.close()
        if not self._busy:
            self._save_kv_on_quit()
            self._close_app()
            return
        # `_shutdown` stays unset until the worker is done: its loop exits on it, and
        # `_confirm` answers False on it, either of which would cut the save short.
        self._interrupt.set()
        self._confirm_event.set()  # a pending confirm counts as a denial
        self._emit("info", "  [stopping the turn and saving…]")

        def _wait():
            idle = threading.Event()
            deadline = time.monotonic() + self._quit_save_wait_s
            while self._busy and time.monotonic() < deadline:
                idle.wait(0.02)
            if not self._busy:
                self._save_kv_on_quit()
            loop = self.app.loop
            if loop is not None:
                loop.call_soon_threadsafe(self._close_app)
            else:
                self._close_app()
        threading.Thread(target=_wait, daemon=True, name="chad-quit").start()

    def _save_kv_on_quit(self):
        """The one save that also writes the engine's cache to disk, so `chad -c` picks
        the conversation up without re-reading it. Only once no turn is running: the
        worker thread owns the engine during a turn, and a turn that would not stop in
        time is left alone — the conversation itself was saved after its last turn."""
        try:
            self.agent.save(kv=True)
        except Exception as e:  # noqa: BLE001 — a checkpoint must never block the quit
            log.warning("resume checkpoint skipped: %s", e)

    def _close_app(self):
        self._shutdown = True
        self._wake.set()
        self._confirm_event.set()
        self.app.exit()

    # -- session reset / plan handoff ------------------------------------

    def _fresh_agent(self, mode: str, resume: list = None,
                     resume_kv: Optional[KVCheckpointRef] = None,
                     resume_meta: Optional[dict] = None) -> bool:
        """Clear the conversation + KV cache and start a new Agent in `mode`, seeded
        with `resume` (a saved transcript) when given.
        Returns False (without resetting) if a turn won't yield in time."""
        if self._busy:
            # A turn is on the worker thread mutating engine._cache / _cached_ids.
            # Signal it to stop and wait for it to unwind before we reset the cache,
            # otherwise we race the live generate().
            self._interrupt.set()
            deadline = time.time() + self._reset_wait_s
            while self._busy and time.time() < deadline:
                time.sleep(0.02)
            if self._busy:
                self._emit("info", "reset deferred: turn still running. Your queued "
                                   "messages are kept.")
                return False
        # Only now is the reset certain: a deferred one must not have eaten the queue.
        self._queue.clear()
        self._steer_queue.clear()
        self.agent = Agent(
            self.engine, ctx_limit=self.ctx_limit, mode=mode,
            thinking=self.thinking, emit=self._emit, confirm=self._confirm,
            should_stop=self._interrupt.is_set, drain_steering=self._drain_steering,
            persist=True, ctx_limit_fn=self._ctx_limit_fn,
            resume=resume, resume_kv=resume_kv, resume_meta=resume_meta,
        )
        self._pending_plan = None
        self._pending_budget_note = None
        # The new Agent drops the tool-side todo list; the pinned panel reads this copy,
        # so clear it too or the old plan stays on screen with nothing behind it.
        self._todos = []
        self._interrupt.clear()        # the new turn must start un-interrupted
        self.engine.reset()
        return True

    def _accept_plan(self, named: str = ""):
        """Accept a plan: clear context and start a fresh implementation session
        (inheriting the session's baseline perms) seeded to execute it. `named` picks
        one by path — a plan written in an earlier session, or revised since the banner
        was shown, is still a plan."""
        path = self._pending_plan
        if named:
            candidate = os.path.abspath(os.path.expanduser(named))
            if not os.path.isfile(candidate):
                self._emit("info", f"no such plan file: {named}")
                return
            path = candidate
        if not path:
            self._emit("info", "no plan pending.")
            recent = _recent_plans()
            if recent:
                self._emit("info", "  plans in ./plans, newest first — accept one "
                                   "with /accept <path>:")
                for rel in recent:
                    self._emit("info", f"    {rel}")
            return
        rel = os.path.relpath(path)
        if not self._fresh_agent(self._base_mode):
            return
        kickoff = (f"Implement the plan in {rel}. Read the whole file first, then "
                   f"execute each step. Run the verification commands when done.")
        self._queue.append(kickoff)
        self._emit("info", f"context cleared · implementing {rel}")
        self._emit("user", kickoff)
        self._wake.set()

    def _handle_resume(self, arg: str):
        """`/resume` lists this directory's recent sessions; `/resume <n>` forks the
        picked one — a fresh Agent (new session_id, cache reset) seeded with the old
        messages, so the original session file is never overwritten."""
        from . import session
        if not arg:
            items = session.list_sessions(os.getcwd(), limit=session.RETAIN)
            if not items:
                self._emit("info", "no saved sessions for this directory.")
                return
            self._resume_list = items
            self._emit("info", "resume which session? type /resume <n>")
            for i, it in enumerate(items, 1):
                self._emit("info", f"  {i}. {session.describe(it)}")
            return
        try:
            n = int(arg)
        except ValueError:
            self._emit("info", "usage: /resume  (to list)  ·  /resume <number>")
            return
        items = self._resume_list or session.list_sessions(os.getcwd(), limit=session.RETAIN)
        if not (1 <= n <= len(items)):
            self._emit("info", "out of range — run /resume to see the list.")
            return
        pick = items[n - 1]
        data = session.load_session(os.getcwd(), pick["session_id"])
        if not data:
            self._emit("info", "could not load that session.")
            return
        if self._busy:
            self._emit("info", "busy — /resume once the current turn finishes.")
            return
        if not self._fresh_agent(self._base_mode, resume=data["messages"],
                                 resume_kv=session.kv_ref(data),
                                 resume_meta=data.get("meta")):
            return
        # The fresh Agent (which already minted a new session_id) was seeded with the
        # restored transcript; its next save() writes a NEW file, leaving the picked one
        # untouched. The engine was reset, so a checkpoint the picked session left can be
        # restored on the first turn like a `chad -c` would.
        self._resume_list = []
        self._emit("info", f"resumed (forked): {session.describe(pick)}")
        self._emit_recap(data["messages"])

    # -- voice mode (/speech) ---------------------------------------------

    def _speech_module(self) -> _SpeechModule:
        """chad.speech, imported on first use unless the TUI was given one."""
        if self._speech is None:
            from . import speech
            self._speech = speech
        return self._speech

    def _toggle_speech(self):
        speech = self._speech_module()
        if self.speech_on:
            was_decoding = self._speech_phase == "transcribing"
            self.speech_on = False
            self._speech_phase = ""
            if self._recorder:
                self._recorder.close()  # mic fully released, warm ring included
            if self._speaker:
                self._speaker.stop()
            # Hand the STT weights back too — a session that dictated once
            # shouldn't carry ~790MB on a machine whose coding model already
            # owns most of RAM. NOT while a decode is in flight: the worker
            # thread holds a live reference to the model inside generate().
            # That take is being discarded anyway (see _job), and the next
            # /speech reloads from the HF cache.
            freed = False
            if not was_decoding:
                freed = speech.release_model()
            self._emit("info", "speech off — mic released."
                               + (" stt weights unloaded." if freed else ""))
            return
        ok, reason = speech.available()
        if not ok:
            self._emit("info", reason)
            return
        from .speech import Recorder, Speaker
        self._speaker = self._speaker or Speaker()
        self._recorder = self._recorder or Recorder()
        # Open the warm stream NOW: the TCC permission prompt fires here, at an
        # explicit /speech, and a denied mic fails here with the reason —
        # not silently as an empty take later.
        try:
            self._recorder.open_stream()
        except Exception as e:
            self._emit("error", f"[mic unavailable: {e}]")
            return
        self.speech_on = True
        self._speech_max_s = int(speech.MAX_TAKE_S)
        self._emit("info", f"speech on — the mic stays open (see status line) with a "
                           f"{self._recorder.PRE_ROLL_S:.2g}s pre-roll so your first "
                           f"word isn't clipped. ctrl-t to talk, ctrl-t again to "
                           f"transcribe, esc discards a take; replies are read aloud "
                           f"(ctrl-c hushes). all local: {speech.stt_model()} + macOS say.")
        try:
            n = len(speech.load_remaps())
            if n:
                self._emit("info", f"  {n} word remap(s) active from {speech.remap_path()}")
        except (ValueError, OSError) as e:
            self._emit("info", f"  word remaps IGNORED — {speech.remap_path()}: {e}")
        # Everything voice mode depends on that ISN'T the mic gets checked here,
        # while the fix is still cheap. Both failures are otherwise invisible
        # until after you've spoken: a bad CHAD_VOICE never raises (say exits
        # nonzero and Speaker swallows it), and a bad CHAD_STT_QUANT raises
        # inside transcribe(), i.e. once the take is already recorded.
        for ok, reason in (speech.tts_status(), speech.stt_status()):
            if not ok:
                self._emit("info", f"  {reason}")
        if not speech.model_cached():
            self._emit("info", "  STT weights aren't cached yet — the first "
                               "ctrl-t transcription downloads them once (the "
                               "status line shows 'transcribing' meanwhile)")

    def _toggle_recording(self):
        """ctrl-t handler (UI thread). STT runs on a helper thread so the
        first-use model download/load can't freeze the input loop; the finished
        transcript is inserted back on the event loop, where buffer edits belong.

        Three threads touch voice mode, and only one of them may touch the
        prompt_toolkit buffer. Who owns what:

            CoreAudio callback          UI thread (event loop)      chad-stt worker
            ──────────────────          ──────────────────────      ───────────────
            Recorder._on_audio          ctrl-t ─► _toggle_recording
              ring/take append            │
              (holds Recorder._lock)      ├─ start()  phase ""─►"recording"
                                          │
                                          ├─ stop()   phase ─►"transcribing"
                                          │      └─ spawn ──────────► _job
                                          │                             │
                                          │                    speech.transcribe
                                          │                    (model load, GPU)
                                          │                             │
                                          │                     phase ─► ""
                                          │        app.invalidate() ◄────┤ (safe:
                                          │                             │  ptk does
                                          │                             │  the hop)
                                    buffer.insert_text ◄────────────────┘ via
                                          │                    loop.call_soon_threadsafe
                                          ▼
                                    reviewed text; Enter still sends it

        The worker NEVER touches self.input.buffer directly — every buffer edit
        crosses back through call_soon_threadsafe. app.invalidate() is the one
        exception it may call outright, because prompt_toolkit does that hop
        itself.
        """
        speech = self._speech_module()
        if self._speech_phase == "transcribing":
            return  # previous utterance still decoding; one at a time
        if not self._recorder.recording:
            self._speaker.stop()  # never transcribe our own TTS
            try:
                self._recorder.start()
            except Exception as e:  # stream died since /speech (device unplugged)
                self._emit("error", f"[mic unavailable: {e}]")
                return
            self._speech_phase = "recording"
            return
        audio = self._recorder.stop()
        self._speech_phase = "transcribing"
        loop = self.app.loop

        def _job():
            try:
                text = speech.transcribe(audio)
            except Exception as e:
                self._emit("error", f"[transcription failed: {e}]")
                return
            finally:
                self._speech_phase = ""
                self.app.invalidate()
            if not text:
                self._emit("info", "heard nothing.")
                return
            # /speech may have been turned off while this decode ran — on first
            # use that window includes the one-time model download. Text
            # appearing in the input box from a mode the user already left
            # reads as a bug, so drop it, and say so rather than swallowing it.
            if not self.speech_on:
                self._emit("info", "speech was turned off — transcript discarded.")
                return
            if loop is not None:
                loop.call_soon_threadsafe(self.input.buffer.insert_text, text)
        threading.Thread(target=_job, daemon=True, name="chad-stt").start()

    def _in_background(self, name: str, job: Callable[[], None]) -> None:
        """Run `job` off the UI thread. Anything that waits on a network or a person
        must: the event loop that would draw its progress is the one it would block."""
        def _run():
            try:
                job()
            except Exception as e:  # noqa: BLE001 — report, keep the session alive
                self._emit("error", f"[{name} failed: {type(e).__name__}: {e}]")
            finally:
                self._dirty = True
        threading.Thread(target=_run, daemon=True, name=f"chad-{name}").start()

    def _speak_reply(self):
        """Read the turn's final prose aloud (worker thread; `say` is a detached
        subprocess, so this never blocks the next queued turn)."""
        from . import speech
        from .toolcall_parse import strip_think
        for m in reversed(self.agent.messages):
            if m.get("role") == "assistant":
                text = speech.spoken_text(strip_think(m.get("content") or ""))
                if text:
                    self._speaker.speak(text)
                return

    # -- input handling --------------------------------------------------

    def _skill_cost(self, text: str) -> int:
        """Tokens a loaded skill will occupy, reported in the confirmation line. A
        gstack skill body can exceed 40k tokens — most of the usable window on this
        hardware — so the cost is shown when it is paid, not inferred later from an
        unexplained compaction."""
        from .agent import skill_token_cost
        return skill_token_cost(self.engine, text)

    def _on_accept(self, buff):
        text = buff.text.strip()
        if not text:
            return False
        if text in ("/exit", "/quit"):
            self._request_quit()
            return False
        # While the weights load in the background the engine isn't built yet, so the
        # commands that reset/compact/reslot the KV cache would crash. Typing a task is
        # fine — it just queues (type-ahead). Everything else waits for the model.
        if not self._model_ready.is_set() and (
                text.startswith(("/reset", "/clear", "/compact", "/ctx", "/resume", "/accept"))):
            self._emit("info", "still loading the model — try that once it's ready.")
            return False
        # A failed load leaves the engine unbuilt: the same commands would crash on it.
        if self._load_error and text.startswith(
                ("/reset", "/clear", "/compact", "/ctx", "/resume", "/accept")):
            self._emit("info", "the model did not load, so there is nothing to act on "
                               "— /exit and see the message above.")
            return False
        if text in ("/reset", "/clear"):
            if self._fresh_agent(self.agent.mode):
                self._emit("info", "session reset.")
            return False
        if text == "/accept" or text.startswith("/accept "):
            self._accept_plan(text[len("/accept"):].strip())
            return False
        if text == "/mode":
            self.agent.cycle_mode()
            self._after_mode_change()
            return False
        if text == "/speech":
            self._toggle_speech()
            return False
        if text == "/compact":
            # Manual context reclaim. Refuse mid-turn (mutating messages under the
            # worker thread would corrupt the in-flight render); ask the user to wait.
            if self._busy:
                self._emit("info", "busy — /compact again once the current turn finishes.")
            else:
                b, a = self.agent.compact_now()
                self._emit("info", f"compacted context: {b:,}→{a:,} tokens"
                                   + (" (already lean)" if a >= b else ""))
            return False
        if text == "/ctx":
            # Read-only and tokenizer-only, so unlike /compact it needs no busy
            # guard — it never mutates the transcript the worker thread is rendering.
            # Allowed mid-turn on purpose: "why is this session compacting already?"
            # is asked while the session is compacting. A concurrent append can make
            # the render inconsistent, which is what the except below is for.
            from .agent import format_ctx_breakdown
            try:
                for ln in format_ctx_breakdown(self.agent.ctx_breakdown()):
                    self._emit("info", "  " + ln)
            except Exception as e:  # noqa: BLE001 - a gauge must not kill the session
                self._emit("info", f"  [context breakdown unavailable: "
                                   f"{type(e).__name__}: {e}]")
            return False
        if text == "/undo" or text == "/restore" or text.startswith("/restore "):
            # Checkout mutates workspace files: refuse mid-turn for the same reason
            # /compact does — the running turn is operating on those files.
            if self._busy:
                self._emit("info", "busy — try again once the current turn finishes.")
                return False
            from . import checkpoint
            ws = os.getcwd()
            arg = text[len("/restore"):].strip() if text.startswith("/restore") else ""
            if text == "/restore" and not arg:
                rows = checkpoint.snapshots(ws)
                if not rows:
                    self._emit("info", "no checkpoints for this workspace yet — "
                                       "snapshots are taken before file edits")
                else:
                    for h, when, label in rows:
                        self._emit("info", f"  {h}  {when}  {label}")
                    self._emit("info", "restore one with /restore <hash>")
                return False
            msg = checkpoint.restore(ws, arg or "HEAD")
            self._emit("info", msg)
            if msg.startswith("restored"):
                # The conversation still says the edit happened. Until the model is
                # told, its next edit will look for text that is no longer in the file.
                self._emit("info", "  chad has not been told about this. Mention it in "
                                   "your next message, or /reset to start clean.")
            return False
        if text == "/resume" or text.startswith("/resume "):
            self._handle_resume(text[len("/resume"):].strip())
            return False
        if text == "/model":
            self._emit("info", f"model {self.engine.model_id} · context "
                               f"{self.engine.effective_ctx:,} (compact at {self.ctx_limit:,}) "
                               f"· mode {self.agent.mode}")
            return False
        if text == "/init":
            target = init_target()
            self._queue.append(init_prompt(target))
            self._emit("user", f"/init — analyzing the project to write {target}"
                       + ("   (queued)" if self._busy else ""))
            self._emit("info", INIT_RELOAD_NOTICE)
            self._wake.set()
            return False
        if text == "/skills":
            from . import skills
            for ln in skills.summary_lines():
                self._emit("info", "  " + ln)
            return False
        if text == "/mcp trust":
            from . import mcp
            for ln in mcp.trust():
                self._emit("info", ln)
            return False
        if text.startswith("/mcp login"):
            from . import mcp
            name = text[len("/mcp login"):].strip()
            if not name:
                self._emit("info", "usage: /mcp login <server>")
                return False
            self._emit("info", f"logging in to {name}… (esc or ctrl-c keeps working)")
            self._in_background("mcp-login", lambda: self._emit(
                "info", mcp.login(name, emit=lambda m: self._emit("info", m))))
            return False
        if text == "/mcp":
            from . import mcp

            def _show():
                for ln in mcp.summary_lines():
                    self._emit("info", "  " + ln)
            self._in_background("mcp", _show)
            return False
        if text == "/help":
            self._emit("info", "shift-tab: cycle mode (normal/auto-accept edits/yolo/plan) "
                               "· esc/ctrl-c: "
                               "interrupt · /init /skills /mcp /mcp trust /mcp login <server> "
                               "/resume /reset /clear /compact /ctx /undo /restore /model /mode /speech /accept /exit "
                               "· /<skill> runs an installed skill (/skills lists them) "
                               "· !cmd shell · @path "
                               "attach · type while busy to steer the running turn "
                               "(applies after the current step) "
                               "· alt-enter/ctrl-j: new line · ctrl-d: quit "
                               "· ctrl-t: dictate (with /speech) · plan ready: type to "
                               "steer, ctrl-g to accept")
            return False
        # Every builtin above matched exactly and returned. What is left that still
        # looks like a command is a typo or a stray argument, unless it is a skill.
        if _skills_mod().is_skill_command(text) is None:
            from . import slash
            msg = slash.unknown_message(
                text, [c.split()[0] for c, _ in SLASH_COMMANDS])
            if msg is not None:
                self._emit("info", msg)
                return False
        # `/<skill>` — the user picked an Agent Skill. Rewrite the line into the skill's
        # instructions and fall through to the normal message path: a skill is guidance
        # for one task, so it rides as a user turn that compaction can reclaim, not as
        # a tool result or a permanent system-prompt block. Everything after the command
        # (`/investigate the flaky test`) carries through as the concrete ask.
        echo = text
        hit = _skills_mod().is_skill_command(text)
        if hit:
            name, task = hit
            text = _skills_mod().load(name, task)
            self._emit("info", f"loaded skill {name} "
                               f"({self._skill_cost(text):,} tokens)")
        # A typed message while a governor budget note is pending = continue fresh:
        # clear context and relaunch, seeding the note + the user's steer.
        if self._pending_budget_note and not self._busy:
            note = self._pending_budget_note
            self._pending_budget_note = None
            if not self._fresh_agent(self._base_mode):
                return False
            seed = f"{text}\n\n[{note}]"
            self._queue.append(seed)
            self._emit("info", "context cleared · continuing with the progress note")
            self._emit("user", echo)
            self._wake.set()
            return False
        # A typed message while a plan is pending = steer: continue the plan-mode
        # session so the model revises the plan file. Drop the pending banner state.
        self._pending_plan = None
        # Mid-run steering (improve 01): input typed while a turn RUNS redirects that
        # turn — the agent injects it after the current step (a pure append, so the
        # warm KV prefix survives) instead of parking it as a new turn that lands too
        # late. `!cmd` keeps the old type-ahead (a shell side-channel, not a message
        # to the model); esc/ctrl-c remain the hard stop.
        if self._busy and not text.startswith("!"):
            self._steer_queue.append(text)
            self._emit("user", echo + "   (steering — applies after current step)")
            return False
        # enqueue the message; echo it (note when it's queued behind running work)
        self._queue.append(text)
        self._emit("user", echo + ("   (queued)" if self._busy else ""))
        self._wake.set()
        return False

    # -- worker thread ---------------------------------------------------

    def _worker(self):
        while not self._shutdown:
            if not self._queue:
                # Idle sweep: a steer can slip in between the finished turn's final
                # drain and `_busy` flipping false — with no turn left to redirect it
                # would sit in `_steer_queue` forever. Only runs between turns, so it
                # can never steal a steer from a live one.
                self._requeue_leftover_steers()
                if not self._queue:
                    self._wake.wait(timeout=0.2)
                    self._wake.clear()
                    continue
            # Hold queued messages until the background weight load finishes (the input
            # accepts and queues them meanwhile, so typing ahead feels instant).
            if not self._model_ready.is_set():
                self._model_ready.wait(timeout=0.2)
                continue
            if self._load_error:
                self._queue.clear()
                self._emit("error", f"[cannot run — model load failed: {self._load_error}]")
                continue
            msg = self._queue.popleft()
            self._busy = True
            self._turn_start = time.monotonic()  # elapsed timer for the status line
            self._gen_tokens = 0
            self._prefilled = 0
            self._prefill_total = 0
            self._think_capped = 0
            is_shell = msg.startswith("!")
            self._phase = "Running" if is_shell else "Thinking"
            self._interrupt.clear()
            try:
                if is_shell:
                    # `!cmd` shell passthrough (Claude-Code parity): run it directly and
                    # show the output without invoking the model. Interruptible via ctrl-c;
                    # not added to the conversation (it's a side-channel convenience).
                    from .tools import tool_bash
                    cmd = msg[1:].strip()
                    if cmd:
                        self._emit("tool", f"Run  {cmd}")
                        # Typed by the person at the terminal, in their own shell's
                        # environment: the guard is there to contain the model.
                        out = tool_bash(cmd, should_stop=self._interrupt.is_set,
                                        env_guard=False)
                        render_passthrough(self._emit, out)
                else:
                    self.agent.run_turn(msg, stream=True)
                    self.agent.save()  # persist conversation for --continue
                    if self.speech_on and self._speaker:
                        self._speak_reply()
                    # A guard ended the turn with no landed+verified change and banked a
                    # progress note: arm the fresh-continue handoff — the next typed
                    # message starts clean, seeded. Loop and repetition stops bank no note
                    # and keep the conversation, so they get their own line.
                    if self.agent.budget_note:
                        self._pending_budget_note = self.agent.budget_note
                        self.agent.budget_note = None
                        self._emit("info", "  type anything to try again in a fresh context "
                                           "(it starts with a short note of what was tried) "
                                           "· /reset starts clean without the note")
                    elif self.agent.stop_kind in ("loop", "repetition"):
                        self._emit("info", "  the conversation is kept — type a smaller, "
                                           "more specific request, or /reset to start clean")
                    # A finished plan-mode turn that wrote a plan file -> offer the
                    # steer (type) / accept (ctrl-g or /accept) handoff.
                    if self.agent.mode == "plan" and self.agent.last_plan_path:
                        self._pending_plan = self.agent.last_plan_path
                        self.agent.last_plan_path = None
                        rel = os.path.relpath(self._pending_plan)
                        self._emit("info", f"plan ready → {rel}")
                        self._emit("info", "  type to steer · ctrl-g (or /accept) "
                                           "to accept & implement")
            except Exception as e:  # noqa: BLE001 — surface, keep the session alive
                log.exception("turn error")   # full traceback -> session.log
                self._emit("error", f"[turn error: {type(e).__name__}: {e}]")
            finally:
                self._requeue_leftover_steers()
                # Commit the turn's trailing (newline-less) line to scrollback and
                # leave a blank line between turns. Without this, the final prose
                # line stays buffered in StdoutProxy until the next newline.
                with self._lock:
                    self._pending.append("\n")
                self._busy = False
                self._settle_ctx_gauge()
                self._dirty = True  # the last busy frame predates the ready line

    def _settle_ctx_gauge(self):
        """Refresh the end-of-turn context gauge WITHOUT re-tokenizing the transcript
The turn's last `ctx` emit already set `_cur_prompt_tokens` to the
        final step's prompt size, and generation then appended ~`_gen_tokens` tokens; the
        sum approximates the new context size at ~zero cost. The old
        `len(self.agent._render())` re-ran apply_chat_template over the whole conversation
        on the worker thread just to nudge a display gauge — pure waste on long sessions."""
        self._cur_prompt_tokens += self._gen_tokens

    def _load_model(self):
        """Load the weights off the UI thread, then adopt the RAM-aware compaction limit
        and unblock the turn worker. Runs once, at startup, only when `finalize` was given."""
        try:
            load_s, ctx_limit = self._finalize()
            self.ctx_limit = ctx_limit
            self.agent.ctx_limit = ctx_limit
            native = self.engine.effective_ctx
            detail = (f"context {ctx_limit:,} · RAM-limited from {native:,} native"
                      if native and ctx_limit < native * 0.95
                      else f"context {ctx_limit:,}")
            self._emit("info", f"ready in {load_s:.0f}s · {detail}")
        except Exception as e:  # noqa: BLE001 — surface load failure; don't hang the worker
            self._load_error = f"{type(e).__name__}: {e}"
            lines = (self._describe_load_error(e) if self._describe_load_error
                     else [f"[model load failed: {self._load_error}]"])
            for ln in lines:
                self._emit("error", ln)
            self._emit("error", "  nothing can run in this session — /exit, then see the "
                                "fix above")
        finally:
            self._model_ready.set()
            self._dirty = True  # the status line leaves its loading state
            self._wake.set()  # nudge the worker if a message was queued while loading

    def _after_mode_change(self):
        """On entering yolo, say so if its sandbox is not there. Once per session: the
        answer cannot change while chad runs. Off the UI thread, because the first
        probe runs a subprocess."""
        if self.agent.mode != "yolo" or self._yolo_noticed:
            return
        self._yolo_noticed = True

        def _check():
            from . import seatbelt
            notice = seatbelt.yolo_notice()
            if notice:
                self._emit("error", notice)
                self._dirty = True
        threading.Thread(target=_check, daemon=True, name="chad-seatbelt").start()

    def _emit_first_task_hint(self):
        """One muted line under the banner on a FRESH session (resume is None): a small
        local model needs a *scoped* ask, so a blinking cursor doesn't invite a
        frontier-sized request that flails. Resumed sessions already have a thread going,
        so they stay hint-free."""
        if self._resume is not None:
            return
        self._emit("muted",
                   'tip: small model, scoped asks — "fix the failing test in '
                   'tests/test_x.py" lands; "improve my codebase" flails. '
                   "shift-tab cycles plan mode.")

    def _emit_recap(self, messages):
        """What the user last asked in a resumed conversation, above the prompt."""
        from . import session
        lines = session.recap(messages)
        if not lines:
            return
        self._emit("muted", "you last asked:")
        for ln in lines:
            self._emit("muted", "  » " + ln)

    async def run(self):
        worker = threading.Thread(target=self._worker, daemon=True)
        worker.start()
        refresher = asyncio.create_task(self._refresher())
        art = banner(self.engine.model_id.split("/")[-1], self.ctx_window,
                     mode=self.agent.mode, native_ctx=self.native_ctx)
        with self._lock:
            self._pending.append("\n" + art + "\n")
        self._emit("info", "shift-tab for modes · /help")
        for ln in instructions_notice():
            self._emit("info", ln)
        self._emit_first_task_hint()
        if self._resume is not None:
            self._emit_recap(self._resume)
        from .tools import env_guard_notice
        notice = env_guard_notice()
        if notice:
            self._emit("muted", notice)
        self._after_mode_change()
        if self._finalize is not None:
            self._emit("info", f"loading {self.engine.model_id.split('/')[-1]}… "
                               "(type ahead — your first message runs when it's ready)")
            threading.Thread(target=self._load_model, daemon=True).start()
        try:
            # raw=True passes our ANSI through untouched; patch_stdout keeps the
            # input/status region pinned below while output scrolls above it.
            with patch_stdout(raw=True):
                await self.app.run_async()
        finally:
            self._shutdown = True
            self._wake.set()
            refresher.cancel()


def run_tui(engine: BaseEngine, ctx_limit: int, mode: str = "normal", thinking: bool = True,
            resume: list = None, ctx_window: int = None, finalize=None, ctx_limit_fn=None,
            native_ctx: int = None,
            describe_load_error: Optional[Callable[[Exception], list[str]]] = None,
            resume_kv: Optional[KVCheckpointRef] = None, resume_meta: Optional[dict] = None):
    asyncio.run(TUI(engine, ctx_limit, mode=mode, thinking=thinking, resume=resume,
                    ctx_window=ctx_window, finalize=finalize, ctx_limit_fn=ctx_limit_fn,
                    native_ctx=native_ctx, describe_load_error=describe_load_error,
                    resume_kv=resume_kv, resume_meta=resume_meta).run())
