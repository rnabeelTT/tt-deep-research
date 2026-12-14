#!/bin/bash
# usage (under flock): run_arm.sh RECIPE LABEL [index]
R=$1; L=$2; IDX=$3
S=${S:-$(cd "$(dirname "$0")" && pwd)}
cd ${REPO:-$HOME/tt-deep-research}
export TTDR_VERSION=ab-llm
[ -n "$TTM_PATH" ] && export PATH="$TTM_PATH:$PATH"
log0() { echo "[$(date +%H:%M:%S)] $2: tt-model=$(command -v tt-model)"; }; log0 x $L
log() { echo "[$(date +%H:%M:%S)] $L: $*"; }
log "lock taken"
log "up start"
uv run ttdr up --recipe $R 2>&1 | grep -v VIRTUAL_ENV > $S/up-$L.log; up=${PIPESTATUS[0]}
log "up exit $up"
if [ "$up" != 0 ]; then log "UP FAILED"; tail -20 $S/up-$L.log; fi
if [ "$up" = 0 ]; then
  if [ "$IDX" = index ]; then
    for c in financebench unidoc; do
      log "index $c"
      uv run ttdr corpus index $c --recipe $R --no-keywords 2>&1 | grep -v VIRTUAL_ENV | tail -5
    done
  fi
  log "eval start"
  uv run ttdr eval run deepagents -s ab-llm --recipe $R --concurrency 8 -p timeout_s=2400 2>&1 | grep -v VIRTUAL_ENV > $S/eval-$L.log
  RUN=$(grep -o 'runs/[0-9-]*-deepagents[-0-9]*' $S/eval-$L.log | tail -1)
  log "eval done run=$RUN"
  if [ -n "$RUN" ]; then
    uv run python - "$RUN" <<'PY'
import json,sys
a=[json.loads(l) for l in open(sys.argv[1]+"/answers.jsonl")]
print("answers",len(a),"errors",[x["id"] for x in a if x.get("error")])
PY
    log "retry"
    uv run ttdr eval retry $RUN --concurrency 8 2>&1 | grep -v VIRTUAL_ENV | tail -2
  fi
fi
if [ "$up" = 0 ] && [ "$L" != C2 ]; then "$(dirname "$0")"/closedbook.sh $R $L; fi
log "down"
uv run ttdr down --recipe $R 2>&1 | grep -v VIRTUAL_ENV | tail -5
tt-model ps 2>&1 | tail -3
for n in $(docker ps --filter label=org.tenstorrent.tt-model --format '{{.Names}}'); do log "still running $n -> docker stop"; tt-model stop "$n" || docker stop -t 120 "$n"; done
log "released"
