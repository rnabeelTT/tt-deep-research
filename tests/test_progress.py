from ttdr import progress


def test_the_bar_fills_by_eighths_within_its_frame():
    assert progress.bar(0).plain == "▕" + " " * progress.BAR_WIDTH + "▏"
    assert progress.bar(1).plain == "▕" + "█" * progress.BAR_WIDTH + "▏"
    assert progress.bar(0.45).plain == "▕████▌     ▏"
    assert progress.bar(1.5).plain == progress.bar(1).plain  # never past full
    assert all(len(progress.bar(f / 37).plain) == progress.BAR_WIDTH + 2 for f in range(38))


def test_the_stepper_marks_the_phases_done_now_and_next(monkeypatch):
    monkeypatch.setattr(progress, "_live", lambda: False)
    progress.phases("Models", "App")
    progress.heading("Serving the default recipe", phase="Models")
    assert progress.stepper().plain == "◉ Models ── ○ App"
    progress.heading("Starting the app", phase="App")
    assert progress.stepper().plain == "✓ Models ── ◉ App"
    progress.finish(ok=False)
    assert progress.stepper().plain == ""  # finished: no phases left over for the next command


def test_a_failed_phase_shows_as_failed(monkeypatch):
    printed = []
    monkeypatch.setattr(progress, "_live", lambda: True)
    monkeypatch.setattr(progress.console, "print", lambda thing: printed.append(thing))
    progress.phases("Models", "App")
    progress.heading("Serving", phase="Models")
    progress.finish(ok=False)
    assert printed[0].plain == "◉ Models ── ○ App"
    assert printed[-1].plain == "✗ Models ── ○ App"


def test_a_running_row_with_a_fraction_shows_its_bar():
    board = progress.Board({"m": "Qwen3.8-27B"})
    board._display = object()  # as on a terminal
    board.set("m", detail="chips 0-3", stage="compiling", extra="20.3 GiB/chip", fraction=0.7)
    line = board._line(board.rows["m"]).plain
    assert "Qwen3.8-27B  chips 0-3  ▕███████   ▏ compiling · 20.3 GiB/chip" in line
    board.set("m", state="done")
    assert "▕" not in board._line(board.rows["m"]).plain  # a finished row drops its bar


def test_a_command_that_stops_before_its_first_phase_shows_no_stepper(monkeypatch):
    printed = []
    monkeypatch.setattr(progress, "_live", lambda: True)
    monkeypatch.setattr(progress.console, "print", lambda thing: printed.append(thing))
    progress.phases("Models", "App")
    progress.finish(ok=False)  # e.g. preflight: tt too old
    assert printed == []


def test_the_ui_address_stands_out_and_reads_the_same_as_plain_text(monkeypatch):
    printed = []
    monkeypatch.setattr(progress.console, "print", lambda thing: printed.append(thing))
    progress.pointer("UI:", "http://localhost:3000")
    progress.pointer("CLI: ttdr jobs")
    ui, cli = printed
    assert ui.plain == "  → UI: http://localhost:3000"  # what a pipe (and tt) reads
    assert not any("dim" in str(span.style) for span in ui.spans)
    assert any("bold color(99) link http://localhost:3000" == str(span.style) for span in ui.spans)
    assert cli.style == "dim"  # the other pointers stay quiet


def test_a_finished_step_settles_as_a_line_of_its_own(monkeypatch):
    printed = []
    monkeypatch.setattr(progress.console, "print", lambda thing: printed.append(thing))
    progress.settled("weights for ns/bundle", "93.3 GB", 605)
    assert printed[0].plain == "✓ weights for ns/bundle  93.3 GB  10m 5s"
