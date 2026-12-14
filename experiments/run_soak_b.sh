#!/bin/bash
# Soak B (a2d6 review): matched-block 4 x 25 tasks, userns / fallback / userns / fallback,
# SAME fixture seed every block -> block pairs are matched on identical prompts+ground truth.
# Sequential blocks only (never concurrent cohorts) — per-invocation mode isolation is
# asserted from provenance: each block's jail.jsonl must be 100% its own mode.
cd ~/research/gcpu
export PYTHONPATH=$HOME/research/gcpu/core:$HOME/research/gcpu/sandbox/py
PY=$HOME/gcpu-env/bin/python
[ -x "$PY" ] || PY=$(command -v python3)
D=logs/soak_b
mkdir -p $D
SEED=20261214
overall=0

boot_gate() { # name port -> sets fail var via return
  local name=$1 port=$2 fail=0 used q
  rm -f /dev/shm/gcpu_fe_${port}*
  rm -rf /tmp/gcpu_serve-gcpu_fe_${port}   # fresh provenance per block: never mix runs in one jail.jsonl
  for q in $(seq 1 40); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 2>/dev/null || echo 0)
    [ "${used:-0}" -lt 500 ] && break
    pgrep -f "gcpu_serve.py.*--port $port" | xargs -r kill -9
    sleep 3
  done
  echo "quiesce gpu=0 used=${used}MiB after $((q*3))s"
  CUDA_DEVICE_ORDER=PCI_BUS_ID "$PY" sandbox/py/frontend/gcpu_serve.py \
    --model ~/qwen4-fp8-view --gpu 0 --port $port --agents 4 --gpu-mem 0.85 --max-model-len 32768 \
    --boot-extra "--agentd-tok $HOME/research/gcpu/sandbox/data/qwen3-4b.sbxt" \
    > "$D/${name}_serve.log" 2>&1 &
  for i in $(seq 1 60); do grep -q '"event": "ready"' "$D/${name}_serve.log" && break; sleep 5; done
  grep -q '"event": "ready"' "$D/${name}_serve.log" || { echo "BOOT_TIMEOUT $name"; fail=1; }
  if [ $fail -eq 0 ]; then
    for i in $(seq 1 20); do curl -s -m 3 "http://127.0.0.1:${port}/v1/agent/tasks/0" >/dev/null 2>&1 && break; sleep 2; done
    curl -s -m 3 "http://127.0.0.1:${port}/v1/agent/tasks/0" >/dev/null 2>&1 || { echo "HTTP_NOT_LISTENING $name"; fail=1; }
  fi
  return $fail
}

run_block() { # name port mode_env expect_mode
  local name=$1 port=$2 mode_env=$3 want=$4 fail=0
  echo "=== BLOCK $name port=$port expect_mode=$want $(date +%T) ==="
  mkdir -p "$D/$name"
  [ -n "$mode_env" ] && export GCPU_JAIL_NO_USERNS=1 || unset GCPU_JAIL_NO_USERNS
  boot_gate "$name" "$port" || fail=1
  if [ $fail -eq 0 ]; then
    HEALTH=$(curl -s -m 5 "http://127.0.0.1:${port}/health")
    echo "health: $HEALTH"
    echo "$HEALTH" | grep -qE '"tool_execution_ready":[[:space:]]*true' || { echo "TOOL_NOT_READY $name"; fail=1; }
    echo "$HEALTH" | grep -qE "\"jail_mode\":[[:space:]]*\"$want\"" || { echo "MODE_MISMATCH_AT_BOOT $name"; fail=1; }
  fi
  if [ $fail -eq 0 ]; then
    timeout 1800 "$PY" experiments/soak_a.py --port $port --dir "$D/$name" --tasks 25 --delay 5 --seed $SEED 2>&1 | tee "$D/${name}_harness.log"
    [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "HARNESS_CRASH $name"; fail=1; }
  fi
  if [ -f "$D/$name/soak_results.jsonl" ]; then
    "$PY" experiments/soak_oracle.py --results "$D/$name/soak_results.jsonl" \
      --prov /tmp/gcpu_serve-gcpu_fe_${port}/jail.jsonl --health "$D/$name/soak_health.jsonl" \
      --expect-mode "$want" --expect-tasks 25 | tee "$D/${name}_verdict.json"
    [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "VERDICT_FAIL $name"; fail=1; }
  else
    echo "NO_RESULTS $name"; fail=1
  fi
  pgrep -f "gcpu_serve.py.*--port $port" | xargs -r kill -9
  pgrep -f "gcpu_fe_$port" | xargs -r kill -9
  sleep 8
  [ $fail -ne 0 ] && overall=1
  echo "=== BLOCK $name done rc=$fail $(date +%T) ==="
}

run_block B1_userns 8881 "" userns
run_block B2_fallback 8882 1 jail_fallback
run_block B3_userns 8883 "" userns
run_block B4_fallback 8884 1 jail_fallback

# matched-block integrity: identical fixture set per block pair + mode purity per block
"$PY" - <<'EOF'
import json
blocks = {n: [json.loads(l) for l in open(f"logs/soak_b/{n}/soak_results.jsonl")]
          for n in ["B1_userns","B2_fallback","B3_userns","B4_fallback"]}
fx = {n: sorted((r["prompt"], r["expected"]) for r in rs) for n, rs in blocks.items()}
pairs_ok = fx["B1_userns"] == fx["B3_userns"] and fx["B1_userns"] == fx["B2_fallback"] == fx["B4_fallback"]
print("MATCHED_FIXTURES:", "OK" if pairs_ok else "MISMATCH")
for n in ["B1_userns","B2_fallback","B3_userns","B4_fallback"]:
    print(n, "tasks=", len(blocks[n]), "exact=", sum(r["exact_match"] for r in blocks[n]))
exact_ok = all(sum(r["exact_match"] for r in blocks[n]) == len(blocks[n]) for n in blocks)
print("ALL_EXACT:", "OK" if exact_ok else "FAIL")
raise SystemExit(0 if (pairs_ok and exact_ok) else 1)
EOF
[ $? -ne 0 ] && overall=1
echo "=== SOAK_B_DONE rc=$overall $(date +%T) ==="
exit $overall
