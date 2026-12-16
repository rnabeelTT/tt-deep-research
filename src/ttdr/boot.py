"""Which stage of its boot each model of a bundle is in, read off its logs: `tt serve`'s
(weights, image, container) and the container's own (device, weights, compile, traces, server).

A cohost bundle's runtime names the member each `cohost:` line is about, so its models get a
stage each; tt's boot checklist reads the same lines (tt-cli c48cbf4). Lines in, stages out (and
when each was reached, by the clock it is given). A line it doesn't know changes nothing, and a
stage only moves forward, so an unfamiliar log leaves a row where it was rather than wrong.

How far a boot has got is time, not a count of stages: each stage weighs what it took on the
model's last boot of the same kind (`durations`, kept by `ttdr up`: cold, filling the device
caches, or warm), or EXPECTED / EXPECTED_COLD before there is one.
"""

import math
import re
import time
from collections.abc import Callable

STAGES = (
    "starting",
    "downloading",
    "pulling the image",
    "starting the container",
    "booting",
    "opening the device",
    "loading weights",
    "compiling",
    "capturing traces",
    "starting its server",
    "server up",
)
"""In boot order. `booting`: the container runs but its log says nothing we know yet."""

BOOT = STAGES[STAGES.index("pulling the image") :]
"""The stages a bar times: everything after the download, which shows its own percent."""

EXPECTED = {
    "pulling the image": 30.0,
    "starting the container": 5.0,
    "booting": 15.0,
    "opening the device": 5.0,
    "loading weights": 60.0,
    "compiling": 120.0,
    "capturing traces": 30.0,
    "starting its server": 15.0,
}
"""Seconds per stage of a warm boot before a model has booted warm once (a cohost bundle,
2026-12-16, rounded)."""

EXPECTED_COLD = EXPECTED | {
    "booting": 25.0,
    "opening the device": 10.0,
    "loading weights": 250.0,
    "compiling": 550.0,
    "capturing traces": 160.0,
}
"""The same for a cold boot, which fills the device caches (the same bundle's first boot)."""

# tt serve's own output (data/logs/serve-<model>.log)
WEIGHTS = re.compile(r"^\s*(✓\s+)?weights (\S+?)@")
IMAGE = re.compile(r"^\s*(✓\s+)?(?:image|docker load) \S+")  # tt 1.3 loads a bundle's image tarball
LAYER_PULL = re.compile(r"^[0-9a-f]{12}: (?:Pulling fs layer|Waiting|Downloading|Extracting)")
CONTAINER = re.compile(r"^\s*✓ container started")
PERCENT = re.compile(r"(\d+)%\|")

# the container's log
DEVICE = re.compile(r"Opening user mode device driver|Starting devices in cluster|Attempting to open mesh device")
MESH = re.compile(r"cohost mesh \S+ open:")
LAYER = re.compile(r"\blayer (\d+) loaded in [\d.]+\s?s\b", re.IGNORECASE)
MEMBER = re.compile(r"cohost: (\S+) (?:(load|load_model)|(?:warmup-)?(compile|capture)): ")
MEMBER_DONE = re.compile(r"cohost: (\S+) (compiled|traces captured)\b")
MEMBER_READY = re.compile(r"cohost: (\S+) ready on port \d+")
ALL_READY = re.compile(r"cohost: all members ready")
DRAM = re.compile(r"cohost: \S+ [\w-]+: \+?-?[\d.]+ GiB/chip DRAM \(total ([\d.]+)\)")
SINGLE = (  # one model's container (vLLM and the like): stage words tt's checklist reads too
    (re.compile(r"Loading checkpoint shards|Loading safetensors|Loading weights|Loading layers"), "loading weights"),
    (re.compile(r"Warming up (?:prefill|decode)|warmup_model_|Done Compiling Model|Starting .*warmup"), "compiling"),
    (re.compile(r"Capturing .*[Tt]race"), "capturing traces"),
    (re.compile(r"Starting vLLM API server|Application startup complete"), "server up"),
)
AFTER = {"load": "compiling", "load_model": "compiling", "compile": "capturing traces",
         "compiled": "capturing traces", "capture": "starting its server",
         "traces captured": "starting its server"}  # a member's line: what it does next


def _within(spent: float, expected: float) -> float:
    """The share of a stage's EXPECTED seconds to show after SPENT: as spent up to 80% of it, then
    slowing so an overrun nears the stage's end without reaching it."""
    if expected <= 0:
        return 0.0
    if spent <= 0.8 * expected:
        return max(spent, 0.0)
    return expected * (1 - 0.2 * math.exp(-(spent - 0.8 * expected) / (0.2 * expected)))


def _words(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


class Boot:
    """One bundle's boot: a stage per model it serves (the host first, then its cohosts), and a
    detail per model (download progress, the layer loading, the group's DRAM per chip).

    NAMES gives each model the words its member may go by: its recipe key, kind and model id
    (`cohost: rerank ...` is the model whose kind is rerank; `qwen38` is Qwen/Qwen3.8-27B)."""

    def __init__(self, names: dict[str, list[str]], clock: Callable[[], float] = time.monotonic):
        self.names = {n: [w for w in map(_words, words) if w] for n, words in names.items()}
        self.clock = clock
        self.stage = dict.fromkeys(names, 0)
        self.entered = {n: {STAGES[0]: clock()} for n in names}  # stage -> when the model reached it
        self.detail = dict.fromkeys(names, "")
        self.dram = ""
        self.cohost = len(names) > 1

    def at(self, name: str) -> str:
        return STAGES[self.stage[name]]

    def fraction(self, name: str, expected: dict[str, float] | None = None) -> float:
        """How far NAME is through its boot. Downloading: the percent tt serve shows. Then time:
        the stages passed and the time in this one, each stage weighing its EXPECTED seconds
        (EXPECTED by default). A stage that runs long slows toward the end of its share, never
        past it."""
        stage = STAGES[self.stage[name]]
        if stage == "downloading":
            found = re.search(r" (\d+)%$", self.detail[name])
            return int(found.group(1)) / 100 if found else 0.0
        if stage == "server up":
            return 1.0
        weights = [max((expected or EXPECTED).get(s, 0.0), 0.0) for s in BOOT[:-1]]
        if not sum(weights):
            weights = [1.0] * len(weights)
        if stage not in BOOT:  # starting
            return 0.0
        at = BOOT.index(stage)
        spent = self.clock() - self.entered[name][stage]
        return (sum(weights[:at]) + _within(spent, weights[at])) / sum(weights)

    def durations(self, name: str, end: float | None = None) -> dict[str, float]:
        """Seconds NAME spent in each boot stage it reached, the last until END (now): what its
        next boot's bar expects. A stage it skipped (cached, say) took 0."""
        reached = sorted(self.entered[name].items(), key=lambda item: item[1])
        ends = [when for _, when in reached[1:]] + [self.clock() if end is None else end]
        took = {stage: round(stop - when, 1) for (stage, when), stop in zip(reached, ends)}
        return {stage: took.get(stage, 0.0) for stage in BOOT[:-1]}

    def reach(self, stage: str, names=None, detail: str | None = None) -> None:
        """Move NAMES (all by default) on to STAGE, never back; a new stage drops the old detail."""
        to = STAGES.index(stage)
        for n in self.stage if names is None else names:
            if to > self.stage[n]:
                self.stage[n], self.detail[n] = to, ""
                self.entered[n][stage] = self.clock()
            if detail is not None and to == self.stage[n]:
                self.detail[n] = detail

    def member(self, name: str) -> str | None:
        """The model a cohost member's name stands for: an exact word first, then one that
        contains it or is contained; None when no single model fits."""
        word = _words(name)
        for fits in (lambda w: w == word, lambda w: len(min(w, word, key=len)) >= 4 and (word in w or w in word)):
            found = [n for n, words in self.names.items() if any(map(fits, words))]
            if len(found) == 1:
                return found[0]
            if found:
                return None
        return None

    def feed(self, line: str) -> None:
        line = line.rstrip()
        if found := WEIGHTS.match(line):
            if not found.group(1):
                self.reach("downloading", detail=found.group(2))  # the repo, e.g. Qwen/Qwen3.8-27B
        elif (found := PERCENT.search(line)) and (getting := self._downloading()):
            for n in getting:
                self.detail[n] = f"{self.detail[n].split(' ')[0]} · {found.group(1)}%"
        elif IMAGE.match(line):
            self.reach("starting the container" if "✓" in line else "pulling the image")
        elif LAYER_PULL.match(line):
            self.reach("pulling the image")
        elif CONTAINER.match(line):
            self.reach("booting")
        elif DEVICE.search(line):
            self.reach("opening the device")
        elif MESH.search(line):
            self.reach("loading weights")
        elif found := LAYER.search(line):
            loading = [n for n, s in self.stage.items() if s <= STAGES.index("loading weights")]
            self.reach("loading weights", loading, detail=f"layer {found.group(1)}")
        elif self.cohost:
            self._cohost(line)
        else:
            for pattern, stage in SINGLE:
                if pattern.search(line):
                    self.reach(stage)

    def downloaded(self, done: int, total: int) -> None:
        """The bundle's weights on disk, DONE of TOTAL bytes: the detail and the bar of every
        model still downloading (tt serve shows no percent when its output goes to a file)."""
        if total <= 0:
            return
        share = min(done / total, 1.0)
        for n in self._downloading():
            repo = self.detail[n].split(" ")[0]
            self.detail[n] = f"{repo} · {done / 1e9:.1f}/{total / 1e9:.1f} GB · {share * 100:.0f}%"

    def _downloading(self) -> list[str]:
        """Models downloading a weights repo we know the name of: a bar is its progress."""
        return [n for n, s in self.stage.items() if STAGES[s] == "downloading" and self.detail[n]]

    def _cohost(self, line: str) -> None:
        if found := DRAM.search(line):
            self.dram = f"{float(found.group(1)):.1f} GiB/chip"
        if ALL_READY.search(line):
            self.reach("server up")
        elif found := MEMBER_READY.search(line):
            self._member(found.group(1), "server up")
        elif found := MEMBER.search(line) or MEMBER_DONE.search(line):
            step = next(g for g in found.groups()[1:] if g)
            self._member(found.group(1), AFTER[step])

    def _member(self, name: str, stage: str) -> None:
        if (model := self.member(name)) is not None:
            self.reach(stage, [model])
