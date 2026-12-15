"""greedy.py OUT.json: fixed greedy prompts over many prompt lengths (sequential), then a mixed-length
concurrent sweep. Saves every greedy answer in full for cross-run comparison."""
import json, sys, time, random, concurrent.futures as cf, urllib.request
U = "http://localhost:20000/v1/chat/completions"
FILL = ("The quarterly report noted that revenue in the northern region grew while costs in logistics fell. "
        "Analysts at the firm attributed the change to new routing software and a milder winter. ")
def ask(text, max_tokens=160, think=False):
    body = {"model": "Qwen/Qwen3.8-27B", "messages": [{"role": "user", "content": text}], "temperature": 0,
            "max_tokens": max_tokens, "chat_template_kwargs": {"enable_thinking": think}}
    r = urllib.request.Request(U, json.dumps(body).encode(), {"content-type": "application/json"})
    t = time.time(); d = json.load(urllib.request.urlopen(r, timeout=900))
    return d["choices"][0]["message"]["content"] or "", round(time.time() - t, 2), d["usage"]["prompt_tokens"]
out = {"greedy": [], "sweep": {}}
for reps in (0, 3, 9, 20, 41, 70, 130, 260, 520):
    q = FILL * reps + f"\nQuestion {reps}: in two sentences, what did the analysts attribute the change to, and why might that matter?"
    a, s, n = ask(q); out["greedy"].append({"reps": reps, "prompt_tokens": n, "s": s, "text": a})
    print("greedy", reps, n, s, repr(a[:70])); sys.stdout.flush()
rnd = random.Random(7); jobs = [FILL * rnd.randint(0, 400) + f"\nSummarize item {i} in one line." for i in range(32)]
t = time.time()
with cf.ThreadPoolExecutor(6) as ex:
    res = list(ex.map(lambda q: ask(q, 64), jobs))
out["sweep"] = {"n": len(res), "wall": round(time.time() - t, 1), "empty": sum(1 for a, _, _ in res if not a.strip())}
print("sweep", out["sweep"])
json.dump(out, open(sys.argv[1], "w"), indent=1)
