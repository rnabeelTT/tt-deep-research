"""Progress on stderr in tt's design language, so `tt launch deep-research` reads as one tool:
a stepper over the phases (✓ done ── ◉ now ── ○ next) and a purple rule per phase, a purple
spinner and bar on what is running, ✓ or ✗ with the time it took, dim details, and gutter
lines (○ a note, → where to look). Without a terminal: plain lines, one per stage a row reaches
and one per finished row, no motion, no bars."""

import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Self

from rich.console import Console, Group
from rich.live import Live
from rich.rule import Rule
from rich.text import Text

ACCENT = "color(99)"  # Tenstorrent purple, as in tt's theme
FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
BAR_WIDTH = 10
EIGHTHS = " ▏▎▍▌▋▊▉"  # a bar fills by eighths of a cell, as tt's does
console = Console(stderr=True, highlight=False)


def duration(seconds: float) -> str:
    """`45.2s`, `3m 34s`: how tt prints the time a step took."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    return f"{int(seconds // 60)}m {int(seconds % 60)}s"


def clock(seconds: float) -> str:
    """`4:38`: how tt prints a counter that is still ticking."""
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes}:{secs:02d}"


def shown(path: Path) -> str:
    """A path as the user would type it: absolute, with ~ for their home."""
    path = path.resolve()
    try:
        return f"~/{path.relative_to(Path.home())}"
    except ValueError:
        return str(path)


_phases: dict[str, str] = {}
"""The phases of the command that is running, in order: title -> pending, active, done or failed."""


def phases(*titles: str) -> None:
    """Name the phases a command goes through: each heading then shows the stepper."""
    _phases.clear()
    _phases.update(dict.fromkeys(titles, "pending"))


def heading(text: str, phase: str | None = None) -> None:
    """A section: on a terminal the stepper (when PHASE is one of `phases`) and a purple rule."""
    if phase in _phases:
        for title in _phases:
            if title == phase:
                break
            _phases[title] = "done"
        _phases[phase] = "active"
    if not _live():
        console.print(Text(text, style="bold"))
        return
    if phase in _phases:
        console.print(stepper())
    console.print(Rule(Text(text, style=f"bold {ACCENT}"), align="left", style="dim"))


def finish(ok: bool = True) -> None:
    """The stepper once more as the record of the run: every phase done, or the current one failed."""
    if any(state != "pending" for state in _phases.values()):  # else it stopped before its first phase
        for title, state in _phases.items():
            if state == "active":
                _phases[title] = "done" if ok else "failed"
            elif ok:
                _phases[title] = "done"
        if _live():
            console.print(stepper())
    _phases.clear()


def stepper() -> Text:
    """`✓ Models ── ◉ App ── ○ Ready`, as tt draws its phases."""
    line = Text(no_wrap=True, overflow="crop")
    looks = {"done": ("✓", "green"), "active": ("◉", f"bold {ACCENT}"), "failed": ("✗", "bold red")}
    for i, (title, state) in enumerate(_phases.items()):
        mark, style = looks.get(state, ("○", "dim"))
        line.append(f"{mark} {title}", style=style)
        if i < len(_phases) - 1:
            line.append(" ── ", style="green" if state == "done" else "dim")
    return line


def bar(fraction: float) -> Text:
    """`▕██████▍   ▏`: a purple bar, filled by eighths of a cell."""
    full, part = divmod(round(max(0.0, min(1.0, fraction)) * BAR_WIDTH * 8), 8)
    filled = "█" * full + (EIGHTHS[part] if part else "")
    return Text.assemble(("▕", "dim"), (filled.ljust(BAR_WIDTH), ACCENT), ("▏", "dim"))


def note(text: str) -> None:
    console.print(Text(f"  ○ {text}", style="dim"))


def settled(label: str, detail: str = "", took: float = 0.0) -> None:
    """A finished step as a permanent line, `✓ label  detail  1m 2s`; above the rows while a
    Board redraws."""
    time_taken = f"  {duration(took)}" if took >= 0.8 else ""
    console.print(Text.assemble(("✓ ", "green"), label, (f"  {detail}" if detail else "", "dim"), (time_taken, "dim")))


def pointer(text: str, url: str = "") -> None:
    """A gutter line: where to look next. With URL, the line to act on: bright, the address in
    bold purple and clickable where the terminal supports links."""
    if not url:
        console.print(Text(f"  → {text}", style="dim"))
        return
    console.print(Text.assemble(("  → ", ACCENT), (f"{text} ", "bold"), (url, f"bold {ACCENT} link {url}")))


def _live() -> bool:
    # Stricter than Rich's is_terminal, which FORCE_COLOR turns on for a pipe.
    return console.is_terminal and sys.stderr.isatty()


class Board:
    """Rows that progress together: running (spinner, ticking clock), done (✓, time taken)
    or failed (✗). A running row may name its stage, shown with the time spent in it, and how far
    along it is, shown as a bar. On a terminal the rows redraw in place; otherwise a row prints
    when it reaches a new stage and once finished."""

    def __init__(self, labels: dict[str, str]):
        now = time.time()
        width = max(map(len, labels.values()), default=0)
        self.rows = {
            key: {
                "label": label.ljust(width),
                "detail": "",
                "stage": "",
                "extra": "",
                "fraction": None,
                "state": "running",
                "began": now,
                "since": now,
            }
            for key, label in labels.items()
        }
        self._display: Live | None = None

    def __enter__(self) -> Self:
        if _live():
            self._display = Live(console=console, get_renderable=self._render, refresh_per_second=8)
            self._display.__enter__()
        return self

    def __exit__(self, *exc) -> None:
        if self._display is not None:
            self._display.__exit__(*exc)

    def set(
        self,
        key: str,
        *,
        detail: str | None = None,
        state: str | None = None,
        stage: str | None = None,
        extra: str | None = None,
        fraction: float | None = None,
    ) -> None:
        """A row reads DETAIL, then (while it runs) a bar at FRACTION and its STAGE, then EXTRA."""
        row = self.rows[key]
        if detail is not None:
            row["detail"] = detail
        if fraction is not None:
            row["fraction"] = fraction
        if extra is not None:
            row["extra"] = extra
        if stage is not None and stage != row["stage"] and row["state"] == "running":
            moved = bool(row["stage"])  # a first stage is where every row starts: not news
            row["stage"], row["since"] = stage, time.time()
            if self._display is None and moved:
                console.print(self._line(row))
        if state and state != row["state"]:
            row["state"], row["took"] = state, time.time() - row["began"]
            if self._display is None:
                console.print(self._line(row))

    def state(self, key: str) -> str:
        return self.rows[key]["state"]

    def _render(self) -> Group:
        lines = [self._line(row) for row in self.rows.values()]
        for line in lines:  # one terminal row each, as tt's live rows: a wrapped row would tear the redraw
            line.no_wrap, line.overflow = True, "ellipsis"
        return Group(*lines)

    def _line(self, row: dict) -> Text:
        now = time.time()
        running = row["state"] == "running"
        stage = row["stage"] if running else ""
        if stage and self._display is not None and now - row["since"] >= 1:
            stage += f" {clock(now - row['since'])}"
        parts = " · ".join(filter(None, [row["detail"], stage, row["extra"]]))
        detail = f"  {parts}" if parts else ""
        if running and self._display is None:  # a stage reached, as one plain line
            took = f"  {duration(now - row['began'])}"
            return Text.assemble(("· ", ACCENT), row["label"], (detail + took, "dim"))
        if row["state"] == "failed":
            return Text.assemble(("✗ " + row["label"], "bold red"), (detail, "dim"))
        if row["state"] == "done":
            took = f"  {duration(row['took'])}" if row["took"] >= 0.8 else ""
            return Text.assemble(("✓ ", "green"), row["label"], (detail, "dim"), (took, "dim"))
        frame = FRAMES[int(now * 10) % len(FRAMES)]
        ticking = f"  {clock(now - row['began'])}"
        line = Text.assemble((f"{frame} ", ACCENT), row["label"])
        if row["fraction"] is None:
            return line.append(detail + ticking, style="dim")
        line.append(f"  {row['detail']}" if row["detail"] else "", style="dim")
        line.append("  ").append_text(bar(row["fraction"]))
        rest = " · ".join(filter(None, [stage, row["extra"]]))
        return line.append(f" {rest}" if rest else "", style="dim").append(ticking, style="dim")


@contextmanager
def step(label: str):
    """One operation as one row: spinning while it runs, then ✓ (or ✗ if it raised). Yields a
    function that sets the row's detail."""
    with Board({"step": label}) as board:
        try:
            yield lambda detail: board.set("step", detail=detail)
        except BaseException:
            board.set("step", state="failed")
            raise
        board.set("step", state="done")


FATAL = re.compile(r"\bTT_(?:FATAL|THROW)\b")
ERROR = re.compile(
    r"\bERROR\b|^Traceback |\b\w+(?:Error|Exception): |^Fatal Python error|Process received signal"
)
FAILURE = 200
"""A crash is in a log's last lines: tt-metal throws and recovers while compiling, so a
TT_THROW further up is noise."""


def cause(lines: list[str], shown: int = 15, end: int = 3) -> list[str]:
    """What to show of a failed log: SHOWN lines from the last TT_FATAL or TT_THROW of its
    failure, else from its first error, then its last END lines (a traceback's message);
    with neither, its last SHOWN lines."""
    recent = range(max(0, len(lines) - FAILURE), len(lines))
    fatal = [i for i in recent if FATAL.search(lines[i])]
    at = fatal[-1] if fatal else next((i for i in recent if ERROR.search(lines[i])), None)
    if at is None:
        return lines[-shown:]
    rest = lines[at + shown :]
    return lines[at : at + shown] + (["…", *rest[-end:]] if len(rest) > end else rest)


def excerpt(path: Path) -> None:
    """The lines of a log that say why it failed, indented under the row that failed."""
    for line in cause(path.read_text(errors="replace").splitlines()):
        console.print(Text(f"    {line}", style="dim"))
