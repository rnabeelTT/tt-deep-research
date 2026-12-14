#!/bin/bash
# usage (inside run_*.sh, stack up): closedbook.sh RECIPE LABEL  -- 60 closed-book items (30 HLE, 30 GPQA), LLM alone
R=$1; L=$2; S=${S:-$(cd "$(dirname "$0")" && pwd)}
cd ${REPO:-$HOME/tt-deep-research}; export TTDR_VERSION=ab-llm
echo "[$(date +%H:%M:%S)] $L: closedbook start"
uv run ttdr eval run b0 -s closedbook --recipe $R --concurrency 16 -p thinking=true -p max_tokens=32768 2>&1 | grep -v VIRTUAL_ENV > $S/cb-$L.log
RUN=$(grep -o 'runs/[0-9-]*-b0[-0-9]*' $S/cb-$L.log | tail -1)
echo "[$(date +%H:%M:%S)] $L: closedbook done run=$RUN"
[ -n "$RUN" ] && uv run ttdr eval retry $RUN --concurrency 16 2>&1 | grep -v VIRTUAL_ENV | tail -2
