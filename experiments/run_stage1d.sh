#!/bin/bash
# Stage-1d acceptance + deterministic soak (A2-D4 step 5 precursor), 2026-12-13.
# Two cells (A2 auto-cap, A2000 regression), 3 consecutive swarm4 reps each.
# swarm4.py ASSERTS exact ground-truth answers and exits nonzero on mismatch.
# Fix vs 1c: wait for HTTP accept, not just the "ready" event (uvicorn binds after).
# PREREQ: kernel.apparmor_restrict_unprivileged_userns=0 on this host, else every
# jail run silently exits 1 (unshare --user denied) and swarm scores 0/4.
cd ~/research/gcpu
export PYTHONPATH=$HOME/research/gcpu/core:$HOME/research/gcpu/sandbox/py
mkdir -p logs/stage1d
PY=$HOME/gcpu-env/bin/python
[ -x "$PY" ] || PY=$(command -v python3)

run_cell() {
  local name=$1 gpu=$2 port=$3 mem=$4 maxlen=$5
  rm -f /dev/shm/gcpu_fe_${port}*
  echo "=== CELL $name gpu=$gpu port=$port $(date +%T) ==="
  # quiesce: a SIGKILLed vLLM takes seconds to release VRAM; booting into that races
  # teardown (instr2 A2d failed: 0.68/14.61 GiB free). Wait for real free memory.
  local used q
  for q in $(seq 1 40); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$gpu" 2>/dev/null || echo 0)
    [ "${used:-0}" -lt 500 ] && break
    pgrep -f "gcpu_serve.py.*--port $port" | xargs -r kill -9
    sleep 3
  done
  echo "quiesce gpu=$gpu used=${used}MiB after $((q*3))s"
  CUDA_DEVICE_ORDER=PCI_BUS_ID "$PY" sandbox/py/frontend/gcpu_serve.py \
    --model ~/qwen4-fp8-view --gpu "$gpu" --port "$port" --agents 4 --gpu-mem "$mem" --max-model-len "$maxlen" --boot-extra "--agentd-tok $HOME/research/gcpu/sandbox/data/qwen3-4b.sbxt" \
    > "logs/stage1d/${name}_serve.log" 2>&1 &
  local ok=0 fail=0
  for i in $(seq 1 60); do
    grep -q "\"event\": \"ready\"" "logs/stage1d/${name}_serve.log" && { ok=1; break; }
    sleep 5
  done
  if [ $ok -ne 1 ]; then echo "BOOT_TIMEOUT $name"; tail -5 "logs/stage1d/${name}_serve.log"; fail=1; fi
  # wait until the HTTP server actually accepts
  local up=0
  if [ $fail -eq 0 ]; then
  for i in $(seq 1 20); do
    curl -s -m 3 "http://127.0.0.1:${port}/v1/agent/tasks/0" >/dev/null 2>&1 && { up=1; break; }
    sleep 2
  done
  if [ $up -ne 1 ]; then echo "HTTP_NOT_LISTENING $name"; fail=1; fi
  fi
  # component health gate (A2-D5): a green engine must never imply a working tool path
  if [ $fail -eq 0 ]; then
  HEALTH=$(curl -s -m 5 "http://127.0.0.1:${port}/health")
  echo "health: $HEALTH"
  echo "$HEALTH" | grep -qE '"tool_execution_ready":[[:space:]]*true' || { echo "TOOL_NOT_READY $name"; fail=1; }
  fi
  if [ $fail -eq 0 ]; then
  for rep in 1 2 3; do
    echo "--- rep $rep $(date +%T) ---"
    timeout 240 "$PY" experiments/swarm4.py "$port" 2>&1 | tee "logs/stage1d/${name}_swarm_rep${rep}.log" | grep -E "ASSERT|final" | head -6
    echo "rep_rc=${PIPESTATUS[0]}"
  done
  # jail health: exit=1 rate on python3 commands in the jail log (jail_ok includes the startup canary record)
  echo "jail_exit1=$(grep -c '\"exit\": 1' /tmp/gcpu_serve-gcpu_fe_${port}/jail.jsonl 2>/dev/null) jail_ok=$(grep -c '\"exit\": 0' /tmp/gcpu_serve-gcpu_fe_${port}/jail.jsonl 2>/dev/null)"
  PROV=/tmp/gcpu_serve-gcpu_fe_${port}/jail.jsonl
  echo "canary_pass=$(grep '\"event\": \"canary\"' "$PROV" 2>/dev/null | grep -c '\"ok\": true') canary_total=$(grep -c '\"event\": \"canary\"' "$PROV" 2>/dev/null) published=$(grep -c '\"result_published\": true' "$PROV" 2>/dev/null) unpublished=$(grep -c '\"result_published\": false' "$PROV" 2>/dev/null) truncated=$(grep -c '\"truncated\": true' "$PROV" 2>/dev/null) modes=$(grep -o '\"mode\": \"[a-z_]*\"' "$PROV" 2>/dev/null | sort -u | paste -sd, -)"
  fi
  # ALWAYS tear down: early returns used to strand a hung serve holding VRAM (instr2 46826).
  pgrep -f "gcpu_serve.py.*--port $port" | xargs -r kill -9
  pgrep -f "gcpu_fe_$port" | xargs -r kill -9
  sleep 8
  return $fail
}

run_cell A2d 0 8861 0.85 32768
run_cell A2000d 1 8862 0.80 16384
echo "=== STAGE1D_DONE $(date +%T) ==="
