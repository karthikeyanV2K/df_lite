import torch, json, glob

out = []
for pat in ["runs/h4_cpt_s*/ckpt.pt", "runs/h5_cpt_s*/ckpt.pt", "runs/h6_cpt_s*/ckpt.pt"]:
    for p in sorted(glob.glob(pat)):
        try:
            ck = torch.load(p, map_location="cpu", weights_only=False)
            out.append(f"{p} -> {json.dumps(ck.get('cpt', {}), sort_keys=True)}")
        except Exception as e:
            out.append(f"{p} ERR {type(e).__name__} {str(e)[:120]}")
Path = None
from pathlib import Path as _P
_P("runs/_review_ckargs.txt").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))
