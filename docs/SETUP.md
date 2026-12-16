# Setup

## One command

```bash
uv sync && uv run ttdr up
```

`ttdr up` does everything below in order: pre-fetches adapters the bundles don't ship (`prefetch` in the recipe), stages chat templates, starts every model that isn't already up at once, each with `tt serve`, pinned to its recipe `chips` (0–1, 2, 3) with tt-model's `--device-id`, logging to `data/logs/serve-<model>.log`, and waits for all of them, a row per model (a cohost bundle's members included) showing the stage its logs show (downloading, the container, loading weights, compiling, capturing traces, its server) and a bar: the download by the bytes on disk, then the boot by time, each stage weighed by what it took on that model's last boot of the same kind, cold or warm (`data/boot-times.json`); the container's own log is copied to `data/logs/boot-<model>.log` as it boots (a recipe model without `chips` makes tt pick: then they start one at a time, largest first), clones and patches AI-Q if needed (the web UI is built from it) (`scripts/setup-aiq.sh`; an installed ttdr's home clones it again when `patches/aiq` changed), runs `docker compose --profile app up -d` and waits for every endpoint. The app images are tagged with a digest of the files they're built from (`TTDR_VERSION`, unless you set it), so a new ttdr, or changed code in a checkout, builds new images on its own and the old ones are removed. `ttdr image-tag` prints the tag this ttdr builds: `tt launch deep-research` compares it with the running app's and runs `ttdr up` again when they differ. App containers (`engine`, `deepagents` with its UI `ui-deepagents` on :3000, `ocr`; AI-Q's `aiq` and `ui` on :3001 only with `features.aiq`) use host networking, so the recipe's localhost URLs reach the models unchanged. `--build` forces a rebuild. Before any of this it checks that the commands it will call are installed (Docker with Compose, tt 1.3.0 or newer, git) and exits with what to install. The sections below are the same steps by hand.

![ttdr up serving the default recipe: a row and a bar per model](img/ttdr-up-boot.png)

## Prerequisites

- QB2 (4× p300c, detected as `p300x2`), Docker with Compose, uv
- tt ≥ 1.3.0 (`tt self update --yes`): older releases pin a tt-model that can't run cohost bundles

## Serve the models

The default recipe serves one cohost bundle: Qwen3.8-27B with DFlash2 on port 8000, the embedder on 8005 and the reranker on 8004, all on chips 0–3. `ttdr up` runs:

```bash
tt serve raahemnabeel/cohost-qwen38-27b-dflash-qwen3vl --yes --port 8000 --detach --profile vision -- --device-id 0,1,2,3
```

The first boot takes about 17 minutes while it fills its caches (about 90 GB: tensors, weights, kernels), later ones about 4. `tt model stop raahemnabeel/cohost-qwen38-27b-dflash-qwen3vl` stops it.

`recipes/ornith-35b.toml` (the previous default) serves three bundles instead. tt assigns chips itself, so start the models one at a time, largest first. All three are community bundles, which is why each command needs `--yes`.

| Port | Model | Bundle | Chips |
|---|---|---|---|
| 8000 | Ornith 1.5 35B-A3B | `raahemnabeel/ornith-1.5-35b-a3b`, profile `p300` | 2 (0–1) |
| 8005 | Qwen3-VL-Embedding-8B | `raahemnabeel/qwen3-vl-embedding-8b` | 1 (2) |
| 8004 | Qwen3-VL-Reranker-8B | `raahemnabeel/qwen3-vl-reranker-8b` | 1 (3) |

```bash
tt serve raahemnabeel/ornith-1.5-35b-a3b --yes --port 8000 -- --profile p300 --max-num-batched-tokens 262144
tt serve raahemnabeel/qwen3-vl-embedding-8b --yes --port 8005
tt serve raahemnabeel/qwen3-vl-reranker-8b --yes --port 8004
```

Ornith takes about 10 minutes from a first pull (4–5 cached). The claim checker (`verify`) is the LLM itself; a recipe can instead put a separate decision model on chip 3 in the reranker's place (Laya, below, is the one the earlier A/Bs used).

**System-only prompts.** Qwen3.5-family chat templates (Ornith, QUEST, Qwen3.8) refuse a request with no user message ("No user query found in messages"). Nothing in the stack sends one: AI-Q's intent classifier did, and `patches/aiq/0012-classifier-user-turn.patch` makes it send its prompt as a user turn, so every model runs with its stock template.

The alternative LLM is gpt-oss-20b: `tt serve jashansinghTT/gpt-oss-20b-blackhole-fast --yes --port 8000 -- --profile p150x2`, with `recipes/llm-gpt-oss-20b.toml` from the `experimental-recipes` branch (on the previous default's layout) on `ttdr` commands. Its sampling must keep `top_k <= 32` (see the recipe).

**Laya workaround.** The bundle's pull leaves out the repo's `multilingual/` folder, but the server checks for the full snapshot and runs offline, so it exits with code 3. Fetch the full snapshot once, before the first serve:

```bash
hf download convaiinnovations/laya --revision 7b928d828b7b0e022f929d9bd2e44165aa270148 \
  --cache-dir ${HF_HOME:-~/.cache/huggingface}/hub
```

To stop a model, run `tt model stop <bundle>`. To see its logs, run `tt model logs <bundle> --follow`.

**Swapping a model:** stop it, reset the chips it held, then serve the new one. Without the reset, the next model can fail to bring its ethernet cores up.

```bash
tt model stop <bundle>
tt device reset <chips> --yes      # only the freed chips; the other models keep running
tt serve <new-bundle> --yes --port 8000 -- --profile <profile>
```

## Start the data services and check everything

```bash
docker compose up -d     # Qdrant :6333, SearXNG :8888, Redis :6379 (localhost only)
uv run ttdr health       # exits 0 only if every endpoint is up
uv run ttdr mcp          # engine MCP server at :9901/mcp (tools: search, fetch_page, get_evidence)
```

Clients call the model endpoints listed in `recipe.toml` directly.

Warm `ttdr health` latencies: llm 1.8 s, embed 17 ms, decide 15 ms, qdrant 4 ms, searxng 0.5 s, redis 3 ms.

## Documents

```bash
uv run ttdr corpus fetch financebench    # 84 pinned 10-K PDFs → data/corpus/financebench (159 MB)
uv run ttdr corpus index financebench    # text layer + page flags → chunks → embeddings → Qdrant (~3 min)
uv run ttdr corpus search "3M capital expenditure 2018" --corpus financebench
uv run ttdr corpus recall                # gold evidence page in top k, FinanceBench
```

Pages are 0-indexed, matching FinanceBench. Each page gets flags: `text_ok`, `image_only`, `bad_text` or `large_figure`. They're written to `data/corpus/<name>/pages.jsonl` for the OCR stage. Image-only pages aren't embedded yet. Chunks are 1,500 characters with a 200-character overlap. Each has an evidence ID such as `3M_2018_10K#p59.0` (doc, page, chunk).

**Search engines.** SearXNG scrapes public engines, and they rate-limit. After a few thousand searches, Brave, DuckDuckGo and Google suspended us ("too many requests", CAPTCHA). `configs/searxng/settings.yml` enables Bing, Yahoo, Mojeek and Startpage as well, to spread the load. Search results are cached in Redis for 24 hours.

## Smoke tests (raw curl)

```bash
# LLM
curl -s localhost:8000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"openai/gpt-oss-20b","messages":[{"role":"user","content":"What is a 10-K?"}],"max_tokens":200}'

# Embeddings (768-dim; Matryoshka 512/256/128 also available)
curl -s localhost:8001/v1/embeddings -H 'content-type: application/json' \
  -d '{"model":"google/embeddinggemma-2","input":["query","passage"]}'

# Decision model: a state plus named questions. Types are noul (0..1), choice (criteria) or score.
curl -s localhost:8002/v1/systemone -H 'content-type: application/json' -d '{
  "state": "Passage: ...\nClaim: ...",
  "questions": {
    "support":  {"type": "choice", "instructions": "Does the passage support the claim?",
                 "criteria": {"supported": "...", "contradicted": "...", "not_enough_info": "..."}},
    "relevant": {"type": "noul", "instructions": "Is the passage relevant to the claim?"}
  }}'
```

Laya also has `/v1/systemone/batch` (many states, shared forward passes) and `/v1/forward` (raw tensors). Each state is capped at 512 tokens, so passages must be chunked to fit. Every question shares a 256-token head budget.

## Measured at bring-up (single request, warm)

| Endpoint | Latency |
|---|---|
| LLM, "Say OK.", 32 max tokens | 1.7 s |
| LLM, one-sentence answer (88 tokens, 39 of them reasoning) | 5.1 s |
| Embeddings, 3 short inputs | 19 ms |
| Laya, 2 questions, ~160 tokens | 10 ms |

## Alternatives

- Don't use `tt-hous/laya-typed-decisions`. It's a specialist for invoices, security, customer service and agent traces, and it got 2 of 3 claim-support checks right (base Laya got 3 of 3).
- The decision model can be `tt-hous/kev-9b` (Qwen3.5-9B base, one chip, port 8008) instead of Laya. Which one we keep is decided at Stage 6.
- gpt-oss-20b also has a `p150x2-throughput` profile, with 32K prefill steps instead of 8K and base-package decode. Decode measured with `ignore_eos`, 256 tokens per request:

  | Profile | 1 stream | 8 | 16 | 32 (aggregate) |
  |---|---|---|---|---|
  | `p150x2` (used) | 34 tok/s | 102 | 130 | 162 tok/s |
  | `p150x2-throughput` | 20 tok/s | 102 | 128 | 162 tok/s |

  The prefill side gets A/B'd at Stage 9.

## AI-Q (research harness)

AI-Q is NVIDIA's deep-researcher blueprint (`NVIDIA-AI-Blueprints/deep-researcher-agent`, Apache-2.0). We configure it rather than fork it: the clone is gitignored, and our config lives in `configs/aiq/`.

```bash
git clone --depth 1 --branch v2.2.1 https://github.com/NVIDIA-AI-Blueprints/deep-researcher-agent external/aiq
(cd external/aiq && git apply ../../patches/aiq/*.patch && uv sync && uv pip install -e ./frontends/cli)
(cd external/aiq/frontends/ui && npm ci)                # Node 22+

uv run ttdr mcp &                                        # engine tools at :9901/mcp, AI-Q's only data source
uv run ttdr aiq-config                                    # recipe + configs/aiq/ttdr.yml → data/aiq/config/ttdr.yml
external/aiq/.venv/bin/nat serve --config_file data/aiq/config/ttdr.yml   # job API at :8100
(cd external/aiq/frontends/ui && npm run build && BACKEND_URL=http://127.0.0.1:8100 PORT=3000 npm start)   # UI at :3000
```

`configs/aiq/ttdr.yml` is a template: AI-Q's structure and each role's intent (thinking on or off, token limits). `ttdr aiq-config` (run by `ttdr up`) fills in the recipe's llm (name, URL, sampling, reasoning control) and MCP URL. It uses our MCP server as the only data source. The clarifier is off, so runs complete unattended. `nat serve` needs no other services: jobs go to SQLite (`data/aiq/jobs.db`), deep research runs on a local Dask cluster, and auth is off (`REQUIRE_AUTH` unset). No NVIDIA API key is needed, because every LLM is `_type: openai`.

Job API, for scripts and evals (`ttdr eval run aiq -p agent=deep_researcher`):

```bash
curl -X POST 127.0.0.1:8100/v1/jobs/async/submit -H 'content-type: application/json' \
  -d '{"agent_type": "deep_researcher", "input": "your question", "data_sources": ["ttdr"]}'
curl 127.0.0.1:8100/v1/jobs/async/job/<id>          # submitted | running | success | failure
curl -N 127.0.0.1:8100/v1/jobs/async/job/<id>/stream  # server-sent events: tool calls, LLM output
curl 127.0.0.1:8100/v1/jobs/async/job/<id>/report
```

`nat run --config_file data/aiq/config/ttdr.yml --input "..."` still runs one question from the command line.

The UI runs as a production build: `npm run dev` (Turbopack) hits the OS file-watch limit on this host.

![Tenstorrent Deep Research home](img/ui-home.png)

**Patches** (`patches/aiq/`, applied to the pinned clone):

- `0001-raise-research-budgets`: AI-Q caps every research budget at its default (100 source-tool calls and 20 research queries per job), sized for paid search APIs. This raises the caps to 1,000 and 60, and the 1-hour wall-clock limit per deep job to 3 hours. Our search is local, so the extra calls cost nothing.
- `0002-agent-loop-guards`: caps `think` at 8 calls and source calls at 40 per agent run; past 40 the search tools are removed, so the agent can only return its result. Without these, Ornith can repeat the same call indefinitely.
- `0004-auto-tool-choice`: on by default (`AIQ_AUTO_TOOL_CHOICE=1`, set from the recipe's `features.auto_tool_choice`; `recipes/aiq-forced-tool-choice.toml` on the `experimental-recipes` branch turns it off): the model chooses its tools instead of LangChain forcing the structured-output tool every turn. Forced choices are served with guided decoding, which slows every request in the batch about 9× on this bundle; AI-Q's text fallbacks recover the structured result when the model answers in JSON text. With it, a deep report takes 18 min instead of 1 h 55 min and FinanceBench is unchanged (docs/LOG.md).
- `0005-truncation-guard`: after a reply is cut off at `max_tokens`, that agent run continues with thinking off; after three, it is told to return its result now; every agent run is capped at 40 model calls. Without it, a researcher that thinks to the limit never returns a result, and LangChain's structured-output retry asks again until the job times out.
- `0006-research-time-budget`: research batches may start only in the first half of the job's time limit; after that `run_research_batch` tells the orchestrator to write the report from the notes it has. Without it, a deep job could research until the time limit and end with no report.
- `0011-connector-imports`: the Files tab's collection picker (the Default collection, named collections, "+ New collection…"; uploads and imports go to the collection shown), the import buttons, one per document store the backend set up (`GET /v1/connectors`), the Google Drive sign-in and picker, the Microsoft sign-in (MSAL) and browser of SharePoint sites and OneDrive, and the dialog that asks which collection imported files go to (docs/CONNECTORS.md). It replaces the earlier `0011-ui-document-collections` Collections section.
- `0003-tenstorrent-branding`: the web UI as "Tenstorrent Deep Research": the Tenstorrent mark (from `tenstorrent/tt-metal` docs, see `configs/branding/SOURCE`) instead of NVIDIA's, page title, the brand colour moved from NVIDIA green to Tenstorrent purple (#7c68fa), and the Documentation link pointing to this repo (github.com/rnabeelTT/tt-deep-research).
- `0014-no-user-menu`: ttdr runs the UI without sign-in, so the app bar's "Default User" avatar and its "Authentication Not Configured" notice are gone; a Settings button holds what that menu also had, the theme and the Documentation link. The sign-in path (REQUIRE_AUTH=true) is unchanged.

The MCP server answers a repeated search from cache, with a note telling the model it already ran that search.

## Kev-9B (decision model challenger)

`tt-hous/kev-9b` hangs at 100% CPU after loading its weights when it boots from its own tensor cache: the tt-metal version in the image needs `TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES=0` (the CLM bundle sets it; Kev's doesn't), and `tt serve` can't pass an environment variable. Until the bundle sets it, start Kev from tt-model's own launch command with the variable added and the chip narrowed to chip 3:

```bash
tt-model serve tt-hous/kev-9b --print --port 8008   # the docker run line tt would use
# run it with: --device /dev/tenstorrent/3 (instead of /dev/tenstorrent)
#              --env TT_MESH_GRAPH_DESC_PATH=/opt/tt-metal/tt_metal/fabric/mesh_graph_descriptors/p150_mesh_graph_descriptor.textproto
#              --env TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES=0  -d
```

It's up in under a minute. Kev and CLM have no `/v1/systemone/batch`; the decision client falls back to one request per state.
