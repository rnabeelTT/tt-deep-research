#!/bin/bash
# session.sh TAG TARGET PROFILE  -- run under flock ~/.cache/ttdr-chips.lock. Boots, measures, stops.
T=$1; TGT=$2; PROF=$3; A=${A:-$(cd "$(dirname "$0")" && pwd)}
cd $A; B=http://localhost:18000; S=localhost:18006
st(){ curl -s $S/ | python3 -c "import json,sys;d=json.load(sys.stdin);print('STATUS', '$1', 'compiles_after_capture', d.get('compiles_after_capture'), 'dram_total', (d.get('dram_gib_per_chip') or {}).get('total'))" 2>&1 | head -c 600; echo; }
echo "== $T lock acquired $(date +%T)"; docker ps --format '{{.Names}}' | grep -i tt-model && { echo "CHIPS BUSY: container running, abort"; exit 3; }
t0=$(date +%s)
timeout 3600 ${TTM:-tt-model} serve "$TGT" --profile "$PROF" --port 18000 --local-only --no-update-check $SERVE_EXTRA > $A/${T}_serve.log 2>&1
echo "serve exit $? after $(( $(date +%s)-t0 )) s $(date +%T)"
if ! docker ps --format '{{.Names}}' | grep -q tt-model && grep -q -E "active ethernet core|Try resetting the board|failed to initialize FW" $A/${T}_serve.log; then
  echo "BOARD-STATE failure: $(grep -m1 -o -E 'TT_THROW[^\n]{0,160}' $A/${T}_serve.log); tt-smi -r $(date +%T)"
  ${TTM:-tt-model} stop "$TGT" >/dev/null 2>&1; tt-smi -r > $A/${T}_reset.log 2>&1; echo "reset exit $?"
  timeout 3600 ${TTM:-tt-model} serve "$TGT" --profile "$PROF" --port 18000 --local-only --no-update-check $SERVE_EXTRA > $A/${T}_serve2.log 2>&1
  echo "serve retry exit $? $(date +%T)"
fi
C=$(docker ps --format '{{.Names}}' | grep tt-model | head -1); echo "container $C"
[ -z "$C" ] && { echo "NO CONTAINER"; tail -30 $A/${T}_serve.log; exit 4; }
docker logs -f $C > $A/${T}_container.log 2>&1 & LP=$!
for i in $(seq 1 120); do curl -sf $B/v1/models >/dev/null && break; sleep 10; done
echo "ready $(date +%T)"; st boot
python3 replay.py run $B R_$T g_idle0 400 | tail -12
python3 replay.py run $B R_$T g_idle1 400 | tail -2; python3 replay.py cmp R_$T g_idle0 g_idle1
echo "== idle stress $(date +%T)"; python3 stress2.py $B cap_$T.jsonl 6 $T-a 400 ${T}_stress_idle.json 2>&1 | tail -8; st after_idle_stress
rm -f $A/stop.busy; python3 ~/cohost-g120-build/val/busy8b.py 18000 $A/stop.busy > $A/${T}_busy.log 2>&1 & BP=$!
sleep 5
echo "== busy stress $(date +%T)"; python3 stress2.py $B cap_$T.jsonl 6 $T-b 400 ${T}_stress_busy.json 2>&1 | tail -40; st after_busy_stress
echo "== greedy busy $(date +%T)"; python3 replay.py run $B R_$T g_busy 400 | tail -12; python3 replay.py cmp R_$T g_idle0 g_busy
touch $A/stop.busy; wait $BP; tail -3 $A/${T}_busy.log
echo "== greedy after $(date +%T)"; python3 replay.py run $B R_$T g_after 400 | tail -12; python3 replay.py cmp R_$T g_idle0 g_after
echo "== idle stress 2 (after busy) $(date +%T)"; python3 stress2.py $B cap_$T.jsonl 6 $T-c 400 ${T}_stress_idle2.json 2>&1 | tail -8; st end
echo "late-compile log lines: $(grep -c -E 'after trace capture|compiled after the trace captures' $A/${T}_container.log)"
grep -E 'after trace capture|compiled after the trace captures|TT_THROW|Out of Memory|Traceback' $A/${T}_container.log | head -20
echo "== stop $(date +%T)"; ${TTM:-tt-model} stop "$TGT" > $A/${T}_stop.log 2>&1; echo "stop exit $?"; tail -3 $A/${T}_stop.log
kill $LP 2>/dev/null; docker ps --format '{{.Names}}' | grep tt-model; echo "== $T done $(date +%T)"
