"""Print the P5 circuit-read and copy-pressure numbers for every P6
checkpoint, in a flat table.

Read-only.
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNS = ROOT / "kaggle" / "out_p6" / "dflite" / "runs" / "p6"
NAMES = ("craft", "A0", "A1", "A2", "A3")


def flat(o, prefix=""):
    out = {}
    if isinstance(o, dict):
        for k, v in o.items():
            out.update(flat(v, f"{prefix}.{k}" if prefix else k))
    elif isinstance(o, (int, float)) and not isinstance(o, bool):
        out[prefix] = o
    return out


def get(d, *cands, default=None):
    for c in cands:
        if c in d and d[c] is not None:
            return d[c]
    return default


print("=" * 84)
print("P5 CIRCUIT READ (the mechanism probe)")
print("=" * 84)
print(f"{'ckpt':7s} {'acc1':>9s} {'gain':>10s} {'top3 gain':>10s} "
      f"{'top3 acc1':>10s} {'placebo gain':>13s} {'top3 drop%':>11s} "
      f"{'val_loss':>10s}")
rows = {}
for name in NAMES:
    p = RUNS / f"p5_{name}.json"
    if not p.exists():
        continue
    f = flat(json.loads(p.read_text(encoding="utf-8")))
    r = {
        "acc1": get(f, "families.random.acc1_second"),
        "gain": get(f, "families.random.gain"),
        "top3_gain": get(f, "ablation.top.families.random.gain"),
        "top3_acc1": get(f, "ablation.top.families.random.acc1_second"),
        "placebo_gain": get(f, "ablation.placebo.families.random.gain"),
        "val_loss": get(f, "ablation.val_loss_before",
                        "ablation.top.val_loss"),
    }
    rows[name] = r

    def fmt(v, w=10, p=4):
        return f"{v:{w}.{p}f}" if isinstance(v, (int, float)) else f"{'-':>{w}s}"
    print(f"{name:7s} {fmt(r['acc1'],9)} {fmt(r['gain'])} {fmt(r['top3_gain'])} "
          f"{fmt(r['top3_acc1'])} {fmt(r['placebo_gain'],13)} "
          f"{fmt(r['val_loss'])}")

print()
print("top-3 ablation gain DROP (G3 needs >= 40%):")
for name, r in rows.items():
    g, t = r["gain"], r["top3_gain"]
    if isinstance(g, (int, float)) and isinstance(t, (int, float)) and g:
        drop = (g - t) / g * 100.0
        mark = "PASS" if drop >= 40.0 else "FAIL"
        print(f"  {name:6s} gain {g:8.4f} -> top3 {t:8.4f}   drop {drop:7.2f}%  {mark}")
    else:
        print(f"  {name:6s} (missing)")

print()
print("=" * 84)
print("COPY PRESSURE (p(target) at copy positions)")
print("=" * 84)
for name in NAMES:
    p = RUNS / f"copy_pressure_{name}.json"
    if not p.exists():
        continue
    f = flat(json.loads(p.read_text(encoding="utf-8")))
    keys = [k for k in f if any(t in k.lower() for t in
             ("p_target", "ptarget", "mean", "runner", "argmax", "median", "p90"))]
    print(f"  --- {name} ---")
    for k in sorted(keys):
        print(f"      {k:58s} {f[k]:+.6f}")

print()
print("=" * 84)
print("ARM RESULT (val loss / steps / wall)")
print("=" * 84)
for name in ("A0", "A1", "A2", "A3"):
    p = RUNS / name / "result.json"
    if not p.exists():
        continue
    r = json.loads(p.read_text(encoding="utf-8"))
    print(f"  {name}: steps={r.get('steps')}  wall={r.get('wall_min'):.2f} min  "
          f"val_loss={r.get('val_loss'):.4f}  lambda={r.get('ul_lambda')}  "
          f"k={r.get('ul_k')}  tokens={r.get('tokens_seen'):,}")
