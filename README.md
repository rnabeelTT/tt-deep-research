# tt-deep-research

Deep research on a Tenstorrent QB2: an agent breaks a question into sub-questions, searches the web and private documents, and writes a cited report whose citations open the exact page. All models run on the box; web search is optional and pluggable.

## Quickstart

On a QB2 (4× p300c), from a fresh machine to a running stack:

```bash
# 1. Once per machine: uv, the tt CLI, Docker usable without sudo
curl -LsSf https://astral.sh/uv/install.sh | sh && source $HOME/.local/bin/env
uv tool install tenstorrent                  # tt >= 1.3.0, which serves every bundle; `tt update` installs drivers and firmware if the box has none
# Docker Engine with the Compose plugin: https://docs.docker.com/engine/install/ubuntu/
sudo usermod -aG docker $USER                # then log out and back in

# 2. The code
git clone https://github.com/rnabeelTT/tt-deep-research && cd tt-deep-research
uv sync

# 3. Everything, one command (first run ~45 min: model downloads, image builds and the bundle's first boot; ~5 min later)
uv run ttdr up

# 4. Use it
#    browser: http://<host>:3000   (from another machine: ssh -L 3000:localhost:3000 <user>@<host>)
uv run ttdr research "your question"
```

`ttdr up` checks first that everything it needs is in place (Docker with Compose and its daemon, tt 1.3.0 or newer, git, a writable model cache: tt's, `$HF_HOME` or `~/.cache/huggingface`) and prints the fix for anything missing. It then serves the models with `tt serve`, each bundle pinned to its chips (`chips` in the recipe; logs in `data/logs/`), builds and starts the app, and exits 0 only when every endpoint is up; rerunning it is safe. The chips must be free: `tt model ps` lists what's serving, and if another workload held them, `tt model stop <bundle>` then `tt device reset --yes` before `ttdr up`. A fresh install has no documents; upload some in the UI (below) or research the web only. Web search needs no API key.

The UI is at `http://<host>:3000` (Deep Agents, the default harness, with a research panel showing the plan, each researcher and every search); AI-Q's own harness can run beside it on :3001 with `ttdr up --aiq` (or `aiq = true` under `[features]` in the recipe). Both keep follow-up conversations: a follow-up is answered from the last report, or researched when it needs new sources. `ttdr up` reads everything from `recipe.toml`: which bundles to serve, in which order, their chat templates, and the endpoints. Models already serving are left as they are. `ttdr down` stops the app, its data services and its models, keeping the data (`--keep-models` leaves the models serving). Every port is a default: when another program holds one, `ttdr up` takes the next free port and prints where the UI is (`data/ports.json` records them for the other commands).

Without a checkout, `uv tool install git+https://github.com/rnabeelTT/tt-deep-research` (or `tt launch deep-research`, currently in beta, which installs it) works too. An installed `ttdr` works in `$TTDR_HOME` (default `~/.tt-deep-research`): it copies its compose file, recipes and configs there, refreshed by each `ttdr up`, and keeps `.env` and `data/` there across upgrades. Run from a checkout, `ttdr` works in the checkout as before.

More: setup in [docs/SETUP.md](docs/SETUP.md), how the pieces fit in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), other clients of the engine (Hermes, coding agents, scripts) in [docs/CLIENTS.md](docs/CLIENTS.md), evals in [docs/EVALS.md](docs/EVALS.md) and [docs/DATASETS.md](docs/DATASETS.md), every A/B in [docs/LOG.md](docs/LOG.md), what we learned in [docs/JOURNEY.md](docs/JOURNEY.md), published competitor scores in [docs/COMPETITORS.md](docs/COMPETITORS.md), the demo plan in [docs/DEMO.md](docs/DEMO.md).

## On another machine

The quickstart above (bundles download from Hugging Face). Collections and indexes are data, not code: index your own documents there, or copy this box's search indexes and restore them instead of re-embedding (`uv run ttdr corpus snapshot`, then `scripts/setup-evals.sh <dir>`; docs/EVALS.md). API keys go in `.env` by hand; web search works without one (SearXNG).

## The stack

The default recipe serves the LLM, embedder and reranker as one bundle on all four chips (chosen by the 2026-12 A/B, docs/LOG.md); `recipes/ornith-35b.toml` serves three bundles on separate chips instead:

| Model | Role | Default (`recipe.toml`) | `ornith-35b` |
|---|---|---|---|
| LLM | planner and researchers with thinking on, writer with thinking off; reads page images | Qwen3.8-27B with DFlash2 speculative decoding, chips 0–3 | Ornith 1.5 35B-A3B, chips 0–1 |
| Qwen3-VL-Embedding-8B | embeds chunks and page images | in the same bundle | chip 2 |
| Qwen3-VL-Reranker-8B | reorders the top 30 search candidates | in the same bundle | chip 3 |

```bash
# The default: one cohost bundle on all four chips
uv run ttdr up

# Separate bundles, one per chip group; search never slows the LLM
uv run ttdr up --recipe ornith-35b
```

In the A/B the default tied the best short-answer score (26 of 36, Ornith-35B 22), wrote the best reports (RACE 0.424; the later Qwen4 recipe writes better ones, more slowly) and finished a job in a third to a ninth of the others' time (median 77 s on the mixed suite); it decodes at 144 tok/s for one user and 538 across 8, about 3x slower while the embedder or reranker works. Its bundle runs moconnor/qwen3.8-27b-QB2 unchanged, with the 8B models ported to its TTNN and a warmup that leaves nothing to compile after trace capture (build and checks in `bundles/cohost-qwen38-dflash/`). The first boot takes about 17 minutes while its caches fill, later ones about 4.

Which recipe (`uv run ttdr recipes` lists them; `ttdr up --recipe <name>` serves one):

| Recipe | Choose it for |
|---|---|
| default (`cohost-qwen38-27b-dflash`) | Most uses: the fastest research and among the most right answers, page images read by the LLM; up to 8 conversations at once |
| `cohost-qwen4-35b-regen` | The best reports (RACE 0.474 against the default's 0.406) and a 1M context, one or two research jobs at a time: fewer short answers right (21 of 36) and 8x the time per job with 8 at once |
| `ornith-35b` | Many users at once (32 conversations), or a stack where search never slows the LLM |
| `inkling-2-mini-split` | The most short factual answers right (27 of 36 against 26) and a 491K context, when 10x the time per question is acceptable |
| `cohost-inkling-2-mini` | Long documents: a 1M-token context per conversation (the default: 262K), one research job at a time; Inkling-2-Mini answers about as well as the default but slows to a crawl while search runs |
| `cohost-ornith-35b` | Reproducing the final benchmark numbers below |
| `web-search-tavily` | The default with Tavily web search instead of SearXNG (no rate-limit lockouts); needs `TAVILY_API_KEY` |

To switch, stop the running one first (`uv run ttdr down`: commands without `--recipe` use the recipe `ttdr up` last started, even one that failed partway), then `ttdr up --recipe` the other. Either way, uploaded scans are searchable by their page image at once and by their OCR text once it lands.

| Layer | What |
|---|---|
| Engine (MCP, :9901) | `search` (web + corpus, reranked), `fetch_page`, `read_page` (the LLM reads a page image), `find_in_document`, `open_pages`, `get_evidence`, `verify` |
| Web search | SearXNG: Yandex, Bing News, OpenAlex, with Brave as the fallback when they return nothing; keyed Tavily, Brave or Serper per recipe |
| Corpus | Qdrant: dense chunks, a BM25 keyword index whose 30 hits join the reranker's pool (on by default; `features.keywords = false` or `ttdr corpus index --no-keywords` per corpus), full-text index for in-document search |
| Harness | LangChain Deep Agents: planner, researcher subagents, outline-then-sections writer for report requests, per-section citation repair, each cited ID linked to its source |

## Final runs (2026-11-05/06)

One locked recipe (`recipes/cohost-ornith-35b.toml`) on one QB2, free web search, blinded Claude graders. Per-type breakdowns and run IDs in [docs/LOG.md](docs/LOG.md).

| Benchmark | Questions | Ours | Published reference points |
|---|---|---|---|
| DeepResearch Bench (RACE) | 50 English tasks | **41.5** | Tongyi DeepResearch 30B below us; frontier products higher, see the deck |
| FinanceBench (10-Ks, shared index) | 150 | **82.7%** | GPT-4-Turbo, shared vector store 19%; whole filing in context 79% |
| UniDoc-Bench (figures and tables in PDFs) | 100 | **76%** | |
| SimpleQA | 100 | **89%** | Perplexity Deep Research 93.9 |
| FRAMES (multi-hop) | 100 | **73%** (66% before sandboxed Python) | Kimi K2-Thinking 87.0 (self-reported), Gemini 1.5 multi-step 66 |
| BrowseComp-Plus (fixed 100k pages, offline) | 96 of first 100 | **72.9%** | Qwen3-Embed-8B rows: GPT-5 71.7, o3 65.9, Tongyi 30B 44.5 |
| HLE, text-only | 50 of first 51 | **26%** | 2025 OpenAI DR 26.6; 2026 agents with tools ~54 |

BrowseComp-Plus and HLE were stopped early for time; every answered question was graded.

## Dev-set results

On one QB2, graded by blinded Claude subagents; dev sets are 40 questions (8 tasks for DRB), so differences under about 10 points are within noise. Details and run IDs in [docs/LOG.md](docs/LOG.md).

| | Result |
|---|---|
| FinanceBench dev (10-K filings) | **87.5%** (thinking on; 82.5% off). Published: GPT-4-Turbo with a shared vector store 19% |
| UniDoc-Bench dev (figures and tables in PDFs) | **80.0%** (thinking on; 75.0% off) |
| DeepResearch Bench dev (cited reports, RACE vs the reference; 0.5 = on par) | **0.445** (agents thinking, writer not; 0.381 off) |
| Deep Agents vs AI-Q deep, same engine, DRB dev | Quality tie (0.429 vs 0.428), Deep Agents 4.5× faster (24 vs 107 min median) |
| BrowseComp-Plus retrieval (100k pages, one search per question, gold doc in top 10) | 42.7% dense + rerank → **52.7%** with 30 BM25 hits added |
| LLM size, 12 FinanceBench + 12 BrowseComp-Plus | Ornith 122B and Qwen3.8-27B tie the 35B; the 35B cohosted with the embedder and reranker is the fastest (197 tok/s single, 1,039 at 32); `recipes/ornith-35b.toml` serves the same models on separate chips, which needs only stock `tt` |
| Models rejected by A/B | gpt-oss-20b (tie, fewer features), QUEST-35B-RL (lost every DRB task, doesn't stop in this harness), Ornith 122B (tie, 2× slower), gpt-oss-120b (last on answers and reports), the older Qwen3.8-27B bundle (no multi-user vision; replaced by the DFlash2 bundle) |
| LLM, 40-item mix (2026-12) | Qwen3.8-27B with DFlash2, cohosted: ties the best answers, best reports, 2–9× faster per job; the new default |

Competitor numbers come with different judges and subsets; [docs/COMPETITORS.md](docs/COMPETITORS.md) lists them with sources, and the final DRB comparison re-judges competitors' published reports with the same Claude graders.

## Your own documents

Documents live in collections; a fresh install has none, and agents are told only about collections that hold documents.

- **Upload in the web UI** (http://localhost:3000): add files at the chat input or in the Files tab of the data-sources panel. It takes PDF, Word (.docx), Markdown and text files. Files go into a collection: the **Default collection** (shared by all chats), or one you pick or make with the Files tab's collection picker. Each collection is a data source you switch on or off per chat in the Data Sources tab, the Default collection included.
- **Named collections:** in the Files tab, pick "+ New collection…" in the collection picker for a name and a description (agents read it to decide when to search it), then add, watch and delete its files there. From a folder: `ttdr corpus upload ~/contracts --collection contracts --description "Signed leases and supplier contracts"`.
- **Choose what to search:** every collection with documents is a switch in the data-sources panel, beside web search. Research searches only the ones switched on.

Each file is indexed in the background: text chunks embedded and BM25-indexed; scanned pages are queued for OCR and each page's OCR text is embedded and BM25-indexed when it lands. The scan is also embedded as a page image, so search finds it at once (with a recipe whose embedder sets `vision = false`, the upload instead waits up to 15 minutes for OCR, and pages read later are indexed in the background). Delete a file in the Files tab to drop it from the index. The UI caps uploads at 1,000 files and 2 GB (`TTDR_UPLOAD_MAX_FILES`, `TTDR_UPLOAD_MAX_MB`); the CLI has no cap. Benchmark document sets (`ttdr corpus fetch`) appear as collections only once indexed.

## Commands

| Command | What |
|---|---|
| `ttdr up` [`--aiq`] / `ttdr down` | Whole stack from the recipe (`--aiq`: also AI-Q's harness on :3001) |
| `ttdr research "…"` [`--shallow`] [`--harness aiq`] | Research with live progress (Deep Agents; `aiq` needs `ttdr up --aiq`) |
| `ttdr verify report.md` [`--revise`] | Check each cited claim against its source |
| `ttdr jobs` | Recent AI-Q research jobs, with progress (`features.aiq`) |
| `ttdr corpus upload FOLDER` [`--collection NAME --description "…"`] | Add a folder of your own documents to a collection (default: the UI's uploads), through the running app (`--url`, default :8200) |
| `ttdr corpus fetch\|index\|keywords\|search\|recall NAME` | Private documents: download, embed and BM25-index (`--no-keywords` to skip BM25), add BM25 to an indexed corpus, search, measure recall (`--rerank`, `--keywords N`) |
| `scripts/setup-evals.sh` [`SNAPSHOT_DIR`] | Everything the evals need on a new machine (docs/EVALS.md) |
| `ttdr corpus snapshot\|restore` | Save the search indexes to files / load them on another machine, instead of re-embedding |
| `ttdr eval build\|run\|ab\|compare\|retry …` | Evals: `ttdr eval run deepagents -s financebench-dev --concurrency 4` |
| `ttdr eval judge-export\|judge-import` | Blinded queues for short answers, graded by Claude subagents |
| `ttdr eval race-export\|race-import` | DeepResearch Bench RACE queues (reports vs the reference) |
| `ttdr bench decode\|tools\|load` | Component and load benchmarks |

`ttdr recipes` lists the recipes meant for use, what each serves and on which chips (`--all` adds any recipe without a description, `--json` for tools); `ttdr up --recipe <name>` starts one by name. Which to choose: [The stack](#the-stack). The other LLMs tried (Ornith 122B, the older Qwen3.8 bundles, gpt-oss, Inkling cohosted) and the A/B and eval recipes (QUEST, BrowseComp-Plus offline, page images, forced tool choice) are on the `experimental-recipes` branch.

## Layout

| Path | What |
|---|---|
| `bundles/` | How the default's cohost bundle is built and checked (not needed to run it) |
| `recipe.toml`, `recipes/` | Model registry, roles, services and features: the single source of truth; overlays for alternatives |
| `compose.yaml`, `configs/`, `docker/` | Data services (Qdrant, SearXNG, Redis), engine and UI images |
| `src/ttdr/engine/` | Research engine: web + corpus search, reranking, page fetch, evidence store |
| `src/ttdr/corpus/` | Documents: PDF text and page flags, chunks, Qdrant dense and BM25 stores, corpus sources |
| `src/ttdr/mcp_server.py` | The engine as MCP tools |
| `src/ttdr/harness.py`, `writer.py` | Deep Agents harness and the sections writer |
| `src/ttdr/quest.py` | QUEST's own ReAct scaffold over the engine (kept for the A/B record) |
| `src/ttdr/evals/` | Eval suites, runner, grading queues, RACE |
| `patches/aiq/` | Small patches to the pinned AI-Q clone |
| `docs/reports/` | Sample deep reports from each harness |

FinanceBench (CC BY-NC 4.0) and UniDoc-Bench are used for internal evaluation only; HLE, GAIA and BrowseComp-Plus data stay out of the repo. Third-party credits are in [NOTICE.md](NOTICE.md).

## License

Apache License 2.0: see [LICENSE](LICENSE). Third-party code and its licenses are listed in [NOTICE.md](NOTICE.md).
