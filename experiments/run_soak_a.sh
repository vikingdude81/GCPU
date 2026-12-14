#!/bin/bash
# Soak A (a2d6 approved contract): X99 A2 cell, 25 batches x 4 randomized tasks.
# Harness records; soak_oracle.py adjudicates INDEPENDENTLY over the artifacts.
# Anatomy copied from run_stage1d.sh (quiesce, ready-gate, fail-flag teardown-always).
cd ~/research/gcpu
export PYTHONPATH=$HOME/research/gcpu/core:$HOME/research/gcpu/sandbox/py
PY=$HOME/gcpu-env/bin/python
[ -x "$PY" ] || PY=$(command -v python3)
PORT=8871
D=logs/soak_a
mkdir -p $D
fail=0
rm -f /dev/shm/gcpu_fe_${port}* /dev/shm/gcpu_fe_${PORT}*
rm -rf /tmp/gcpu_serve-gcpu_fe_${PORT}   # fresh provenance per run: never mix runs in one jail.jsonl
echo "=== SOAK_A start $(date +%T) ==="
# quiesce for real free VRAM
for q in $(seq 1 40); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 2>/dev/null || echo 0)
  [ "${used:-0}" -lt 500 ] && break
  pgrep -f "gcpu_serve.py.*--port $PORT" | xargs -r kill -9
  sleep 3
done
echo "quiesce gpu=0 used=${used}MiB after $((q*3))s"
CUDA_DEVICE_ORDER=PCI_BUS_ID "$PY" sandbox/py/frontend/gcpu_serve.py \
  --model ~/qwen4-fp8-view --gpu 0 --port $PORT --agents 4 --gpu-mem 0.85 --max-model-len 32768 \
  --boot-extra "--agentd-tok $HOME/research/gcpu/sandbox/data/qwen3-4b.sbxt" \
  > "$D/serve.log" 2>&1 &
for i in $(seq 1 60); do grep -q '"event": "ready"' "$D/serve.log" && break; sleep 5; done
grep -q '"event": "ready"' "$D/serve.log" || { echo "BOOT_TIMEOUT"; tail -5 "$D/serve.log"; fail=1; }
if [ $fail -eq 0 ]; then
  for i in $(seq 1 20); do curl -s -m 3 "http://127.0.0.1:${PORT}/v1/agent/tasks/0" >/dev/null 2>&1 && break; sleep 2; done
  curl -s -m 3 "http://127.0.0.1:${PORT}/v1/agent/tasks/0" >/dev/null 2>&1 || { echo "HTTP_NOT_LISTENING"; fail=1; }
fi
if [ $fail -eq 0 ]; then
  HEALTH=$(curl -s -m 5 "http://127.0.0.1:${PORT}/health")
  echo "health: $HEALTH"
  echo "$HEALTH" | grep -qE '"tool_execution_ready":[[:space:]]*true' || { echo "TOOL_NOT_READY"; fail=1; }
fi
if [ $fail -eq 0 ]; then
  timeout 3600 "$PY" experiments/soak_a.py --port $PORT --dir $D --batches 25 --delay 10 2>&1 | tee "$D/harness.log"
  [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "HARNESS_CRASH"; fail=1; }
fi
# adjudicate independently (oracle re-parses raw artifacts; exit 0 only on PASS)
if [ -f "$D/soak_results.jsonl" ]; then
  "$PY" experiments/soak_oracle.py --results "$D/soak_results.jsonl" \
    --prov /tmp/gcpu_serve-gcpu_fe_${PORT}/jail.jsonl --health "$D/soak_health.jsonl" \
    --expect-mode userns --expect-tasks 100 | tee "$D/verdict.json"
  VERDICT_RC=${PIPESTATUS[0]}
  echo "VERDICT_RC=$VERDICT_RC"
  [ $VERDICT_RC -eq 0 ] || fail=1
else
  echo "NO_RESULTS"; fail=1
fi
pgrep -f "gcpu_serve.py.*--port $PORT" | xargs -r kill -9
pgrep -f "gcpu_fe_$PORT" | xargs -r kill -9
sleep 8
echo "=== SOAK_A_DONE rc=$fail $(date +%T) ==="
exit $fail
