"""After judge-export: drop DRB rows (RACE-graded) with stub verdicts; copy blinded chunks to a dir with no keymap."""
import json, shutil, sys
from pathlib import Path
q = Path(sys.argv[1]); blind = Path(sys.argv[2])
keymap = json.loads((q / "keymap.json").read_text())
drb = {k for k, (_, iid) in keymap.items() if iid.startswith("drb_")}
blind.mkdir(parents=True, exist_ok=True)
stubs = []
for f in sorted(q.glob("queue-*.jsonl")):
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    keep = [r for r in rows if r["key"] not in drb]
    stubs += [r["key"] for r in rows if r["key"] in drb]
    f.write_text("".join(json.dumps(r) + "\n" for r in keep))
    (blind / f.name).write_text(f.read_text())
    print(f.name, len(keep))
(q / "verdicts-drb-stub.jsonl").write_text("".join(json.dumps({"key": k, "grade": "C", "reason": "DRB: graded by RACE"}) + "\n" for k in stubs))
shutil.copy(q / "rubric.md", blind / "rubric.md")
print("drb stubs", len(stubs))
