#!/bin/bash
# usage (under flock): [SOLO=1] [NOCB=1] run_arm_cb.sh RECIPE LABEL [index]
# $S/extra-LABEL.sh, if present, runs with the stack up (args RECIPE LABEL) before closed-book.
# SOLO=1 adds ab-llm-solo at concurrency 1 (single-job latency); NOCB=1 skips the closed-book set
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
print("answers",len(a),"errors",[x["id"] for x in a if x.get("error")],
      "end_message",sum("<|end_message|>" in (x.get("text") or "") for x in a))
PY
    log "retry"
    uv run ttdr eval retry $RUN --concurrency 8 2>&1 | grep -v VIRTUAL_ENV | tail -2
  fi
  if [ "$SOLO" = 1 ]; then
    log "solo start"
    uv run ttdr eval run deepagents -s ab-llm-solo --recipe $R --concurrency 1 -p timeout_s=2400 2>&1 | grep -v VIRTUAL_ENV > $S/solo-$L.log
    SRUN=$(grep -o 'runs/[0-9-]*-deepagents[-0-9]*' $S/solo-$L.log | tail -1)
    log "solo done run=$SRUN"
    [ -n "$SRUN" ] && uv run ttdr eval retry $SRUN --concurrency 1 2>&1 | grep -v VIRTUAL_ENV | tail -2
  fi
fi
if [ "$up" = 0 ] && [ -f "$S/extra-$L.sh" ]; then log "extra start"; bash "$S/extra-$L.sh" "$R" "$L"; log "extra done"; fi
if [ "$up" = 0 ] && [ "$L" != C2 ] && [ "$NOCB" != 1 ]; then "$(dirname "$0")"/closedbook.sh $R $L; fi
log "down"
uv run ttdr down --recipe $R 2>&1 | grep -v VIRTUAL_ENV | tail -5
tt-model ps 2>&1 | tail -3
for n in $(docker ps --filter label=org.tenstorrent.tt-model --format '{{.Names}}'); do log "still running $n -> docker stop"; tt-model stop "$n" || docker stop -t 120 "$n"; done
log "released"
