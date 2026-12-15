"""bench.py OUT.json: decode speed, 1 and 8 users, idle and with the embedder + reranker busy."""
import json, sys, time, threading, concurrent.futures as cf, httpx
U = "http://localhost:20000/v1/chat/completions"
P = ["Explain how a heat pump works, step by step.", "Write a short story about a lighthouse keeper.",
     "Compare TCP and UDP for a video game.", "Describe the causes of the 2008 financial crisis.",
     "How do vaccines train the immune system?", "Summarize the plot of Hamlet.",
     "What makes a good API design? Give examples.", "Explain gradient descent to a high-school student."]
def one(p, n=256):
    t = time.time(); first = None; toks = 0
    with httpx.stream("POST", U, json={"model": "Qwen/Qwen3.8-27B", "messages": [{"role": "user", "content": p}],
            "max_tokens": n, "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}}, timeout=600) as r:
        for line in r.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]": continue
            d = json.loads(line[6:])
            if d.get("usage"): toks = d["usage"]["completion_tokens"]
            if first is None and d.get("choices") and (d["choices"][0]["delta"].get("content") or d["choices"][0]["delta"].get("reasoning_content")): first = time.time()
    e = time.time()
    return {"ttft": first - t, "decode_tps": (toks - 1) / (e - first) if toks > 1 else 0, "toks": toks, "wall": e - t}
def busy(stop):
    import base64, glob, io, pypdfium2 as pdfium
    pg = pdfium.PdfDocument(sorted(glob.glob("/home/raahem/tt-deep-research/data/corpus/unidoc/*.pdf"))[0])[0]
    b = io.BytesIO(); pg.render(scale=1.5).to_pil().save(b, "PNG"); img = base64.b64encode(b.getvalue()).decode()
    while not stop:
        try:
            httpx.post("http://localhost:20005/v1/embeddings", json={"model": "e", "input": ["some passage text " * 40, {"image": img}]}, timeout=120)
            httpx.post("http://localhost:20004/v1/rerank", json={"model": "r", "query": "energy", "documents": ["passage " * 60] * 8 + [{"image": img}]}, timeout=120)
        except Exception: pass
out = {}
one(P[0], 32)  # warm
r = [one(p) for p in P[:3]]
out["1u"] = {"decode_tps": round(sum(x["decode_tps"] for x in r) / 3, 1), "ttft_ms": round(1000 * sum(x["ttft"] for x in r) / 3)}
t = time.time()
with cf.ThreadPoolExecutor(8) as ex: r = list(ex.map(one, P))
w = time.time() - t
out["8u"] = {"total_tps": round(sum(x["toks"] for x in r) / w, 1), "per_user_decode_tps": round(sum(x["decode_tps"] for x in r) / 8, 1), "ttft_ms": round(1000 * sum(x["ttft"] for x in r) / 8)}
stop = []; th = [threading.Thread(target=busy, args=(stop,)) for _ in range(2)]; [x.start() for x in th]; time.sleep(5)
r = [one(p) for p in P[:2]]
out["1u_busy"] = {"decode_tps": round(sum(x["decode_tps"] for x in r) / 2, 1), "ttft_ms": round(1000 * sum(x["ttft"] for x in r) / 2)}
stop.append(1); [x.join() for x in th]
print(json.dumps(out)); json.dump(out, open(sys.argv[1], "w"), indent=1)
