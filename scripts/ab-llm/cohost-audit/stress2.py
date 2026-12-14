"""stress2.py <base> <cap.jsonl> <conc> <salt> <max_tokens> <out.json>: replay captured chat reqs concurrently (sampled params as captured), flag garbage, dump outputs."""
import json, sys, threading, queue, re
sys.path.insert(0, sys.argv[0].rsplit('/',1)[0])
from replay import post
base, cap, conc, salt, mt, outp = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5]), sys.argv[6]
BADTOK = ('<|endoftext|>', '<|reserved', '<|im_start|>', '<|vision_', '<|box_', '<|fim_')
def garbage(t):
    if any(b in t for b in BADTOK): return True
    w = re.findall(r"[A-Za-z]{2,}", t)
    return len(t) > 80 and len(w) < len(t) / 25
recs = [json.loads(l)['req'] for l in open(cap)]
recs = [r for r in recs if r]
q = queue.Queue(); [q.put((i, r)) for i, r in enumerate(recs)]
bad, err, res = [], [], {}
def w():
    while True:
        try: i, r = q.get_nowait()
        except queue.Empty: return
        r = dict(r); r.pop('stream', None); r.pop('stream_options', None); r.pop('max_completion_tokens', None); r['max_tokens'] = mt
        if salt != '-': r['cache_salt'] = salt
        try:
            o = post(f'{base}/v1/chat/completions', r)
            m = o['choices'][0]['message']; c = m.get('content') or ''
            rs = m.get('reasoning_content') or m.get('reasoning') or ''
            g = garbage(c) or garbage(rs) or (not m.get('tool_calls') and not c.strip() and not rs.strip())
            res[i] = {'c': c, 'r': rs, 'tools': m.get('tool_calls'), 'usage': o['usage'], 'finish': o['choices'][0]['finish_reason'], 'bad': g}
            if g: bad.append(i); print('BAD', i, o['usage']['prompt_tokens'], repr((rs[:100], c[:100])), flush=True)
        except Exception as e:
            err.append(i); print('ERR', i, str(e)[:200], flush=True)
ts = [threading.Thread(target=w) for _ in range(conc)]; [t.start() for t in ts]; [t.join() for t in ts]
json.dump(res, open(outp, 'w'))
print('done', len(res), 'bad', len(bad), sorted(bad), 'err', len(err), sorted(err), flush=True)
