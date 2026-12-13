#!/bin/bash
# Stage-1 acceptance after X99 driver reboot (2026-12-13):
# auto worker-cap on A2 (expect 1) + A2000 regression (expect 4), 4-agent swarm each.
cd ~/research/gcpu
rm -f /dev/shm/gcpu_fe_8852* /dev/shm/gcpu_fe_8853*
export PYTHONPATH=$HOME/research/gcpu/core:$HOME/research/gcpu/sandbox/py
mkdir -p logs/stage1
PY=$HOME/gcpu-env/bin/python
[ -x "$PY" ] || PY=$(command -v python3)

run_cell() {
  local name=$1 gpu=$2 port=$3
  echo "=== CELL $name gpu=$gpu port=$port $(date +%T) ==="
  CUDA_DEVICE_ORDER=PCI_BUS_ID "$PY" sandbox/py/frontend/gcpu_serve.py \
    --model ~/qwen4-fp8-view --gpu "$gpu" --port "$port" --agents 4 --gpu-mem 0.85 --boot-extra "--agentd-tok $HOME/research/gcpu/sandbox/data/qwen3-4b.sbxt" \
    > "logs/stage1/${name}_serve.log" 2>&1 &
  local ok=0
  for i in $(seq 1 60); do
    grep -q "READY" "logs/stage1/${name}_serve.log" && { ok=1; break; }
    sleep 5
  done
  [ $ok -eq 1 ] || { echo "BOOT_TIMEOUT"; tail -5 "logs/stage1/${name}_serve.log"; }
  grep -o "worker[s]*[^,}\"]*\(auto\|[0-9]\+\)[^,}\"]*" "logs/stage1/${name}_serve.log" | head -3
  timeout 240 "$PY" experiments/swarm4.py "$port" 2>&1 | tee "logs/stage1/${name}_swarm.log"
  pkill -9 -f "gcpu_serve.py.*--port $port" 2>/dev/null
  pkill -9 -f "gcpu_fe_$port" 2>/dev/null
  sleep 5
}

run_cell A2_auto 0 8852
run_cell A2000_auto 1 8853
echo "=== STAGE1_DONE $(date +%T) ==="
