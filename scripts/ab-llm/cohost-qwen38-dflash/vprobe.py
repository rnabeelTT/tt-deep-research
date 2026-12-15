"""vprobe.py OUT.json: the embedder and reranker on page images (QWEN3VL_COHOST_VISION=1)."""
import base64, io, json, sys, glob, time, threading, httpx, pypdfium2 as pdfium
pdfs = sorted(glob.glob("/home/raahem/tt-deep-research/data/corpus/unidoc/*.pdf"))[:8]
imgs, texts = [], []
for p in pdfs:
    pg = pdfium.PdfDocument(p)[0]; b = io.BytesIO(); pg.render(scale=1.5).to_pil().save(b, "PNG")
    imgs.append(base64.b64encode(b.getvalue()).decode())
    texts.append(" ".join(pg.get_textpage().get_text_range().split())[:600])
E, R = "http://localhost:20005/v1/embeddings", "http://localhost:20004/v1/rerank"
def emb(inp): return [d["embedding"] for d in httpx.post(E, json={"model": "Qwen/Qwen3-VL-Embedding-8B", "input": inp}, timeout=300).json()["data"]]
def cos(a, b):
    import math; return sum(x * y for x, y in zip(a, b)) / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))
out = {}
t = time.time(); iv = emb([{"image": i} for i in imgs]); out["embed_images_s"] = round(time.time() - t, 2)
tv = emb([x for x in texts])
own = sum(1 for i in range(8) if max(range(8), key=lambda j: cos(tv[i], iv[j])) == i)
out["text_to_own_image_nearest"] = f"{own}/8"
top = 0; scores = []
for i in range(8):
    r = httpx.post(R, json={"model": "Qwen/Qwen3-VL-Reranker-8B", "query": texts[i][:300], "documents": [{"image": x} for x in imgs]}, timeout=300).json()
    s = [0.0] * 8
    for x in r["results"]: s[x["index"]] = x["relevance_score"]
    top += max(range(8), key=lambda j: s[j]) == i; scores.append(round(s[i], 3))
out["rerank_own_page_top"] = f"{top}/8"; out["rerank_own_scores"] = scores
# repeatability with the LLM busy
stop = []
def busy():
    while not stop:
        try: httpx.post("http://localhost:20000/v1/chat/completions", json={"model": "Qwen/Qwen3.8-27B", "messages": [{"role": "user", "content": "Write 300 words about rivers."}], "max_tokens": 400}, timeout=300)
        except Exception: pass
ths = [threading.Thread(target=busy) for _ in range(4)]; [t_.start() for t_ in ths]; time.sleep(3)
iv2 = emb([{"image": i} for i in imgs]); stop.append(1); [t_.join() for t_ in ths]
out["image_embed_busy_vs_idle_min_cos"] = round(min(cos(a, b) for a, b in zip(iv, iv2)), 6)
print(json.dumps(out)); json.dump(out, open(sys.argv[1], "w"), indent=1)
