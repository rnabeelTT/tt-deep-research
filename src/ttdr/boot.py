"""Which stage of its boot each model of a bundle is in, read off its logs: `tt serve`'s
(weights, image, container) and the container's own (device, weights, compile, traces, server).

A cohost bundle's runtime names the member each `cohost:` line is about, so its models get a
stage each; tt's boot checklist reads the same lines (tt-cli c48cbf4). Pure: lines in, stages
out. A line it doesn't know changes nothing, and a stage only moves forward, so an unfamiliar
log leaves a row where it was rather than wrong.
"""

import re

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

# tt serve's own output (data/logs/serve-<model>.log)
WEIGHTS = re.compile(r"^\s*(✓\s+)?weights (\S+?)@")
IMAGE = re.compile(r"^\s*(✓\s+)?image \S+")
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


def _words(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


class Boot:
    """One bundle's boot: a stage per model it serves (the host first, then its cohosts), and a
    detail per model (download progress, the layer loading, the group's DRAM per chip).

    NAMES gives each model the words its member may go by: its recipe key, kind and model id
    (`cohost: rerank ...` is the model whose kind is rerank; `qwen38` is Qwen/Qwen3.8-27B)."""

    def __init__(self, names: dict[str, list[str]]):
        self.names = {n: [w for w in map(_words, words) if w] for n, words in names.items()}
        self.stage = dict.fromkeys(names, 0)
        self.detail = dict.fromkeys(names, "")
        self.dram = ""
        self.cohost = len(names) > 1

    def at(self, name: str) -> str:
        return STAGES[self.stage[name]]

    def fraction(self, name: str) -> float:
        """How far NAME is through its boot: the stages it has passed of all of them, a download
        filling its own stage by the percent tt serve shows."""
        at = self.stage[name]
        part = 0.0
        if STAGES[at] == "downloading" and (found := re.search(r" (\d+)%$", self.detail[name])):
            part = int(found.group(1)) / 100
        return min(1.0, (at + part) / (len(STAGES) - 1))

    def reach(self, stage: str, names=None, detail: str | None = None) -> None:
        """Move NAMES (all by default) on to STAGE, never back; a new stage drops the old detail."""
        to = STAGES.index(stage)
        for n in self.stage if names is None else names:
            if to > self.stage[n]:
                self.stage[n], self.detail[n] = to, ""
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
                self.detail[n] = f"{self.detail[n].split(' ')[0]} {found.group(1)}%"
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
