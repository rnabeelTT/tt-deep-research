import pytest

from ttdr.boot import BOOT, EXPECTED, Boot

SERVE_LOG = """\
warning: raahemnabeel/cohost-qwen38-27b-dflash-qwen3vl is not a verified community bundle.
✓ Container runtime  docker
✓ Resolving tt-model  d121c50
Serving raahemnabeel/cohost-qwen38-27b-dflash-qwen3vl via tt-model …
weights Qwen/Qwen3.8-27B@1d4bf0f2…
model-00003-of-00011.safetensors:  34%|###4      | 1.68G/4.98G [00:12<00:24, 136MB/s]
✓ weights Qwen/Qwen3.8-27B@1d4bf0f2
  ✓ host ready  docker 29.5.1 · tt devices · hugepages
  ✓ image tt-model/cohost-qwen38-27b-dflash-qwen3vl:2f6eec805103
  ✓ container started
  → endpoint (once ready):  http://127.0.0.1:8000
"""
"""What `tt serve --detach` writes to data/logs/serve-ornith.log (trimmed from a real serve)."""

CONTAINER_LOG = """\
2026-12-15 20:13:37,832 tt_cohost INFO cohost: started qwen38 (pid 30) on port 20000
[qwen38] (APIServer pid=30) INFO 12-15 20:13:56 [base.py:261] Multi-modal warmup completed in 9.605s
2026-12-15 20:13:51.734 | info     |          Device | Opening user mode device driver (tt_cluster.cpp:235)
2026-12-15 20:13:52,913 tt_cohost INFO cohost mesh P150x4 open: 4 devices
2026-12-15 20:13:52,925 tt_cohost INFO cohost: qwen38 waits for the app members to load
2026-12-15 20:14:12,472 tt_cohost INFO cohost: embed load: +8.55 GiB/chip DRAM (total 8.55); L1 held 4.5 KiB/core
2026-12-15 20:14:12,472 tt_cohost INFO cohost: embed load_model: loaded
2026-12-15 20:14:12,473 tt_cohost INFO cohost: rerank load: +0.00 GiB/chip DRAM (total 8.55); L1 held 4.5 KiB/core
2026-12-15 20:14:12,473 tt_cohost INFO cohost: rerank load_model: loaded
layer 6 loaded in 11s
2026-12-15 20:16:20,338 tt_cohost INFO cohost: qwen38 load_model: +11.74 GiB/chip DRAM (total 20.30); L1 held 94.1 KiB/core
2026-12-15 20:16:30,430 tt_cohost INFO cohost: qwen38 initialize_from_config: +5.40 GiB/chip DRAM (total 25.70); L1 held 94.1 KiB/core
2026-12-15 20:18:43,171 tt_cohost INFO cohost: embed warmup-compile: +0.01 GiB/chip DRAM (total 25.70); L1 held 94.1 KiB/core
2026-12-15 20:18:43,171 tt_cohost INFO cohost: embed compiled
2026-12-15 20:24:45,747 tt_cohost INFO cohost: rerank warmup-compile: +-0.02 GiB/chip DRAM (total 29.32); L1 held 95.0 KiB/core
2026-12-15 20:24:45,747 tt_cohost INFO cohost: rerank compiled
2026-12-15 20:24:45,749 tt_cohost INFO cohost: qwen38 compile: +3.62 GiB/chip DRAM (total 29.32); L1 held 95.0 KiB/core
2026-12-15 20:24:45,749 tt_cohost INFO cohost: qwen38 compiled
2026-12-15 20:25:18,339 tt_cohost INFO cohost: qwen38 capture: +0.19 GiB/chip DRAM (total 29.51); L1 held 95.0 KiB/core
2026-12-15 20:25:18,339 tt_cohost INFO cohost: qwen38 traces captured
2026-12-15 20:25:23,431 tt_cohost INFO cohost: embed warmup-capture: +0.02 GiB/chip DRAM (total 29.53); L1 held 95.0 KiB/core
2026-12-15 20:25:23,431 tt_cohost INFO cohost: embed traces captured
INFO:     Uvicorn running on http://0.0.0.0:20005 (Press CTRL+C to quit)
2026-12-15 20:25:28,211 tt_cohost INFO cohost: embed ready on port 20005
2026-12-15 20:25:40,216 tt_cohost INFO cohost: qwen38 ready on port 20000
"""
"""The lines that matter of a real boot of the default bundle (`docker logs`, 2026-12-15),
plus a layer line as a cold load prints it."""

NAMES = {
    "ornith": ["ornith", "chat", "Qwen3.8-27B"],
    "qwen3vl_embed": ["qwen3vl_embed", "embed", "Qwen3-VL-Embedding-8B"],
    "reranker": ["reranker", "rerank", "Qwen3-VL-Reranker-8B"],
}


def _stages(boot: Boot) -> dict[str, str]:
    return {n: boot.at(n) for n in boot.stage}


def _feed(boot: Boot, log: str, upto: str | None = None) -> None:
    for line in log.splitlines():
        boot.feed(line)
        if upto and upto in line:
            return


def test_cohost_members_are_the_recipes_models():
    """`qwen38` is Qwen/Qwen3.8-27B, `embed` the model whose kind is embed; a member the recipe
    doesn't serve is nobody's."""
    boot = Boot(NAMES)
    assert [boot.member(m) for m in ("qwen38", "embed", "rerank", "whisper")] == [
        "ornith", "qwen3vl_embed", "reranker", None
    ]


CAPTURE = (
    "2026-12-15 13:24:29,061 tt_cohost INFO cohost: embed warmup-capture: "
    "+0.02 GiB/chip DRAM (total 8.06); L1 held 0.0 KiB/core"
)


@pytest.mark.parametrize(
    "line, model, stage",
    [
        (CAPTURE, "qwen3vl_embed", "starting its server"),
        ("2026-12-15 13:24:29,062 tt_cohost INFO cohost: embed traces captured", "qwen3vl_embed",
         "starting its server"),
        ("2026-12-15 13:24:31,500 tt_cohost INFO cohost: rerank ready on port 20004", "reranker", "server up"),
        ("2026-12-15 13:20:02,113 tt_cohost INFO cohost: embed load_model: loaded", "qwen3vl_embed", "compiling"),
    ],
)
def test_a_members_line_moves_that_model_alone(line, model, stage):
    boot = Boot(NAMES)
    boot.feed(line)
    assert {n: boot.at(n) for n in NAMES} == {n: stage if n == model else "starting" for n in NAMES}


def test_a_layer_line_is_the_detail_of_the_models_still_loading():
    boot = Boot(NAMES)
    boot.feed("layer 6 loaded in 11s")
    assert {n: (boot.at(n), boot.detail[n]) for n in NAMES} == dict.fromkeys(
        NAMES, ("loading weights", "layer 6")
    )


def test_serve_log_stages_apply_to_the_whole_bundle():
    boot = Boot(NAMES)
    _feed(boot, SERVE_LOG, upto="34%")
    assert set(_stages(boot).values()) == {"downloading"}
    assert boot.detail["reranker"] == "Qwen/Qwen3.8-27B · 34%"
    _feed(boot, SERVE_LOG)
    assert set(_stages(boot).values()) == {"booting"}


def test_each_member_gets_its_own_stage_from_the_cohost_lines():
    boot = Boot(NAMES)
    _feed(boot, CONTAINER_LOG, upto="cohost mesh")
    assert set(_stages(boot).values()) == {"loading weights"}
    _feed(boot, CONTAINER_LOG, upto="rerank load_model: loaded")
    assert _stages(boot) == {"ornith": "loading weights", "qwen3vl_embed": "compiling", "reranker": "compiling"}
    assert boot.dram == "8.6 GiB/chip"
    boot.feed("layer 6 loaded in 11s")  # the LLM is the one still loading
    assert boot.detail == {"ornith": "layer 6", "qwen3vl_embed": "", "reranker": ""}


def test_a_whole_cohost_boot_walks_every_stage_in_order():
    boot = Boot(NAMES)
    seen = {n: [] for n in NAMES}
    for line in (SERVE_LOG + CONTAINER_LOG).splitlines():
        boot.feed(line)
        for n, stage in _stages(boot).items():
            if not seen[n] or seen[n][-1] != stage:
                seen[n].append(stage)
    assert seen["ornith"] == [
        "starting", "downloading", "starting the container", "booting", "opening the device",
        "loading weights", "compiling", "capturing traces", "starting its server", "server up",
    ]
    assert seen["qwen3vl_embed"][-4:] == ["compiling", "capturing traces", "starting its server", "server up"]
    assert seen["reranker"][-1] == "capturing traces"  # its capture line hasn't come yet
    assert boot.dram == "29.5 GiB/chip"


def test_an_unknown_log_changes_nothing_and_stages_never_go_back():
    boot = Boot(NAMES)
    for line in ("", "Traceback (most recent call last):", "cohost: ??? load: garbage", "\x1b[2K 0%|"):
        boot.feed(line)
    assert set(_stages(boot).values()) == {"starting"}
    boot.feed("2026-12-15 20:25:40,216 tt_cohost INFO cohost: qwen38 ready on port 20000")
    boot.feed("2026-12-15 20:13:51.734 | info | Device | Opening user mode device driver")
    assert boot.at("ornith") == "server up" and boot.at("reranker") == "opening the device"
    boot.feed("cohost: all members ready")
    assert set(_stages(boot).values()) == {"server up"}


def test_a_single_model_boot_reads_vllm_lines():
    boot = Boot({"ornith": ["ornith", "chat", "Ornith-1.5-35B-A3B"]})
    for line, stage in [
        ("Opening user mode device driver", "opening the device"),
        ("Loading safetensors checkpoint shards:  50% Completed | 4/8", "loading weights"),
        ("INFO Warming up prefill for sequence length: 4096", "compiling"),
        ("INFO Capturing decode trace", "capturing traces"),
        ("INFO Starting vLLM API server 0 on http://0.0.0.0:8000", "server up"),
    ]:
        boot.feed(line)
        assert boot.at("ornith") == stage



class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_a_download_bar_is_the_percent_tt_serve_shows():
    boot = Boot(NAMES)
    _feed(boot, SERVE_LOG, upto="34%")
    assert boot.fraction("ornith") == pytest.approx(0.34)


def test_the_bar_is_the_time_spent_against_what_each_stage_took_last_time():
    clock = Clock()
    boot = Boot(NAMES, clock=clock)
    took = dict.fromkeys(BOOT[:-1], 0.0) | {"loading weights": 100.0, "compiling": 300.0, "capturing traces": 100.0}
    boot.reach("loading weights")
    clock.now = 50
    assert boot.fraction("ornith", took) == pytest.approx(50 / 500)
    boot.reach("compiling")
    clock.now = 50 + 150
    assert boot.fraction("ornith", took) == pytest.approx((100 + 150) / 500)
    clock.now = 50 + 3000  # a cold compile, ten times as long: nears the end of compiling, no further
    assert boot.fraction("ornith", took) == pytest.approx(400 / 500)
    assert boot.fraction("ornith", took) <= 400 / 500
    boot.reach("server up")
    assert boot.fraction("ornith", took) == 1.0


def test_without_a_last_boot_the_bar_expects_a_warm_one():
    clock = Clock()
    boot = Boot(NAMES, clock=clock)
    boot.reach("compiling")
    passed = sum(EXPECTED[s] for s in BOOT[: BOOT.index("compiling")])
    assert boot.fraction("ornith") == pytest.approx(passed / sum(EXPECTED.values()))


def test_a_boot_records_what_each_stage_took_and_zero_for_the_ones_it_skipped():
    clock = Clock()
    boot = Boot(NAMES, clock=clock)
    clock.now = 2
    boot.reach("booting")  # image and container cached: never seen
    clock.now = 20
    boot.reach("loading weights")
    clock.now = 155
    boot.reach("compiling", ["ornith"])
    took = boot.durations("ornith", end=260)
    assert took["pulling the image"] == 0.0 and took["booting"] == 18.0
    assert took["loading weights"] == 135.0 and took["compiling"] == 105.0
    assert set(took) == set(BOOT[:-1])


def test_a_measured_download_is_the_bar_and_the_detail_of_every_model_downloading():
    boot = Boot(NAMES)
    _feed(boot, SERVE_LOG, upto="weights Qwen")  # tt serve's file output: no percent
    boot.downloaded(23_300_000_000, 93_300_000_000)
    assert boot.detail["ornith"] == "Qwen/Qwen3.8-27B · 23.3/93.3 GB · 25%"
    assert boot.fraction("ornith") == pytest.approx(0.25)
    boot.reach("booting")
    boot.downloaded(93_300_000_000, 93_300_000_000)  # done downloading: no row is changed
    assert boot.detail["ornith"] == ""


def test_a_bundles_image_load_is_the_image_stage():
    boot = Boot(NAMES)
    boot.feed("docker load tt-model/cohost-qwen38-27b-dflash-qwen3vl:31f2fb4858cc…")
    assert boot.at("ornith") == "pulling the image"
    boot.feed("✓ docker load tt-model/cohost-qwen38-27b-dflash-qwen3vl:31f2fb4858cc  21.6s")
    assert boot.at("ornith") == "starting the container"
