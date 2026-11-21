import json
import sys

rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
step_idx = max(1, len(rows) // 8)
for r in rows[::step_idx] + ([rows[-1]] if rows[-1] not in rows[::step_idx] else []):
    print(f"step {r['step']:6d}  val_loss {r['val_loss']:.4f}")
