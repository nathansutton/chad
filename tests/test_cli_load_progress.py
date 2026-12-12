"""cli.load_progress_writer: what a slow first load prints outside the TUI."""
import io

from chad.cli import load_progress_writer


class _Tty(io.StringIO):
    def isatty(self):
        return True


def test_log_gets_one_line_per_phase_not_per_percent():
    out = io.StringIO()
    say = load_progress_writer(out)
    for pct in (0, 1, 2, 50, 99):
        say(f"converting for MLX, first start only: {pct}%")
    say("saving the converted copy (15 GB, first start only)")
    say("")
    assert out.getvalue() == ("  converting for MLX, first start only: 0%\n"
                              "  saving the converted copy (15 GB, first start only)\n")


def test_tty_rewrites_one_line_and_clears_it_when_done():
    out = _Tty()
    say = load_progress_writer(out)
    say("converting for MLX, first start only: 3%")
    say("")
    assert out.getvalue() == ("\r  converting for MLX, first start only: 3%\x1b[K"
                              "\r\x1b[K")
