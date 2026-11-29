"""Extract the REAL diverged loss series from the three deltakeep pretrain
arms into a small fixture, so the divergence detector's positive control is a
real run and not a synthetic one.

The fixture keeps every logged window (step, loss). Three arms x 544 windows
= ~1,632 rows, a few tens of kB.

Write-once, local, no network.
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
DK = pathlib.Path(r"X:\ai\Temp\deltakeep")
OUT = ROOT / "data" / "fixtures" / "diverged_deltakeep_pretrain.json"

RE = __import__("re").compile(r"step\s+(\d+)/(\d+)\s+loss\s+([0-9]*\.?[0-9]+)")


def log_text(path):
    t = path.read_text(encoding="utf-8", errors="replace")
    chunks = []
    for line in t.splitlines():
        s = line.strip().lstrip(",")
        if not s.startswith("{"):
            continue
        try:
            o = json.loads(s)
        except Exception:
            continue
        d = o.get("data")
        if isinstance(d, str):
            chunks.append(d)
    return "".join(chunks) if chunks else t


arms = {}
for arm in ("pretrain-s13", "pretrain-s7331", "pretrain-seat"):
    p = DK / "kaggle" / f"_log_{arm}.json"
    if not p.exists():
        raise SystemExit(f"missing {p}")
    t = log_text(p)
    hits = RE.findall(t)
    arms[arm] = {
        "total_steps": int(hits[0][1]),
        "vocab_size": 32000,
        "series": [[int(s), float(v)] for s, _t, v in hits],
    }
    losses = [float(v) for _s, _t, v in hits]
    print(f"{arm}: {len(hits)} windows  total_steps={hits[0][1]}  "
          f"first={losses[0]:.3f} min={min(losses):.3f} max={max(losses):.3f} "
          f"last={losses[-1]:.3f}")

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps({
    "what": "REAL diverged training runs. deltakeep pretrain arms, 2026-11-29. "
            "All three report kernel status COMPLETE and all three have a loss "
            "that rises from ~10.30 (random-init for a 32,768-token vocabulary "
            "is ln(32768)=10.398) to 41-56 nats. These are the POSITIVE "
            "CONTROL for scripts/detect_divergence.py.",
    "source": "deltakeep runs/_log_pretrain-{s13,s7331,seat}.json "
              "(Kaggle session logs, de-JSONified)",
    "arms": arms,
}, indent=1), encoding="utf-8")
print(f"wrote {OUT} ({OUT.stat().st_size:,} bytes)")
