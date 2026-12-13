import sys, time, json
sys.path.insert(0, ".")
from gcpu_core.abi import Client, run_requests
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(sys.argv[2])
c = Client(sys.argv[1])
prompts = ["What is a GPU warp?", "Write a haiku about rain.", "List three prime numbers.", "Explain KV cache in one sentence."]
reqs = []
for i, p in enumerate(prompts):
    out = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, enable_thinking=False)
    ids = out["input_ids"] if "input_ids" in out else out
    reqs.append((i + 1, ids, 40, {"eos": [tok.eos_token_id]}))
t0 = time.time(); res = run_requests(c, reqs, timeout_s=60); dt = time.time() - t0
for rid, r in res.items():
    print(rid, r["flags"], len(r["tokens"]), repr(tok.decode(r["tokens"])[:120]))
print(json.dumps(c.stats())); print("wall", round(dt, 3))
c.close()
