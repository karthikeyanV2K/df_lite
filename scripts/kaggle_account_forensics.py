"""SUPERSEDED -- kept only as the record of a failed test.

This script's per-token isolation (copy a token into a temp dir, set
KAGGLE_CONFIG_DIR) DOES NOT WORK with Kaggle CLI 2.2.5: token auth reads
KAGGLE_API_TOKEN or the fixed ~/.kaggle/access_token, never the config dir.
Its own negative control caught this -- a bogus token was "accepted". Every
probe in this script therefore used the default token.

Use scripts/kaggle_token_identity.py instead. It sets KAGGLE_API_TOKEN per
probe, asserts a bogus token fails first, and reads the true account from
`kaggle config view` (username resolved by token introspection).

Original (invalid) docstring follows.

Forensic check: do the local Kaggle token files belong to ONE account or SEVERAL?

The user's observation (correct): the five files are all 37 bytes, access_token and
access_token.acc2 are identical, and acc1/acc3/acc4 are different strings.
That proves FOUR DISTINCT TOKEN STRINGS. It does not prove four accounts -- one
account can hold several active API tokens.

This script tests ACCOUNT IDENTITY per token string, with a negative control:

  1. file table: size, mtime, sha256 (are the strings really different?)
  2. for EACH token, an ISOLATED config dir containing only that one token, then
       kaggle quota                          -> per-account GPU/TPU counters
       kaggle kernels list --mine            -> the account's own kernel inventory
       kaggle datasets list --mine           -> the account's own dataset inventory
       kaggle kernels status <private kernel>  -> owner-only resource
       kaggle datasets files <private dataset> -> owner-only resource
  3. NEGATIVE CONTROL: a bogus token must FAIL every call. If it does not, the
     isolation is broken and every "token" was silently using the default file.
  4. direct HTTP whoami attempts (bearer token) as a second, CLI-independent probe.

Interpretation:
  - same --mine inventories + same quota counters on different token strings
    => ONE account, several tokens.
  - different inventories/counters => genuinely different accounts.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

HOME = Path(os.environ.get("USERPROFILE", str(Path.home())))
KD = HOME / ".kaggle"
PY = sys.executable

PRIVATE_KERNEL = "karthikeyanv2k/p2-arms"
PRIVATE_DATASET = "karthikeyanv2k/p2-common-readset"

ENV_DROP = ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_text(path.read_text(encoding="utf-8", errors="replace"))


def run(cmd: list[str], cfg_dir: Path, timeout: int = 240) -> tuple[int, str, str]:
    env = dict(os.environ)
    env["KAGGLE_CONFIG_DIR"] = str(cfg_dir)
    env["PYTHONIOENCODING"] = "utf-8"
    for k in ENV_DROP:
        env.pop(k, None)
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", env=env, timeout=timeout)
        return p.returncode, (p.stdout or "").strip(), (p.stderr or "").strip()
    except subprocess.TimeoutExpired:
        return 124, "", "timeout"


def first_line(text: str, default: str = "") -> str:
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    return lines[0] if lines else default


def quota_of(out: str) -> str:
    keep = []
    for line in out.splitlines():
        s = line.strip()
        if s.startswith("GPU") or s.startswith("TPU"):
            keep.append(" ".join(s.split()))
    return " | ".join(keep) if keep else "(no quota lines)"


def refs_of(out: str, limit: int = 6) -> tuple[int, list[str]]:
    rows = []
    for line in out.splitlines():
        s = line.strip()
        if not s or "," not in s:
            continue
        first = s.split(",")[0].strip()
        if first.lower() in ("ref", "name", "fileName"):
            continue
        if "/" in first:
            rows.append(first)
    return len(rows), rows[:limit]


def http_probe(token: str) -> list[str]:
    """Try the internal Connect endpoints with a bearer token."""
    results = []
    bodies = {
        "GetCurrentUser": b"{}",
    }
    for name, body in bodies.items():
        url = f"https://www.kaggle.com/api/i/users.UserService/{name}"
        req = urllib.request.Request(
            url, data=body, method="POST",
            headers={"Authorization": f"Bearer {token}",
                     "Content-Type": "application/json",
                     "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                txt = r.read(600).decode("utf-8", "replace")
                results.append(f"{name}: HTTP {r.status} {txt[:300]}")
        except Exception as e:  # noqa: BLE001
            code = getattr(e, "code", "ERR")
            results.append(f"{name}: HTTP {code} {str(e)[:160]}")
    return results


def main() -> None:
    print("== 1. the token files ==")
    files = sorted([p for p in KD.glob("access_token*") if p.is_file()])
    if not files:
        raise SystemExit(f"no access_token files in {KD}")
    rows = []
    for p in files:
        txt = p.read_text(encoding="utf-8", errors="replace").strip()
        st = p.stat()
        rows.append((p.name, st.st_size, sha256_file(p), txt))
        print(f"  {p.name:22s} {st.st_size:3d} B  "
              f"{pd_time(st.st_mtime)}  sha256 {sha256_file(p)[:16]}...")
    kj = KD / "kaggle.json"
    if kj.exists():
        blob = json.loads(kj.read_text(encoding="utf-8"))
        print(f"  kaggle.json: username={blob.get('username')!r} "
              f"key={str(blob.get('key'))[:6]}...")
    else:
        print("  kaggle.json: absent (KGAT token files only)")

    groups: dict[str, list[str]] = {}
    for name, _, digest, _ in rows:
        groups.setdefault(digest, []).append(name)
    print(f"\n  {len(rows)} files -> {len(groups)} distinct token strings")
    for digest, names in groups.items():
        print(f"    {digest[:12]}...  {names}")

    print("\n== 2. auth mechanism actually used by this CLI ==")
    try:
        import inspect
        import kaggle.api.kaggle_api_extended as m
        src = inspect.getsource(m).splitlines()
        shown = 0
        for i, line in enumerate(src, 1):
            s = line.strip()
            if ("Bearer" in s or "access_token" in s
                    or "KAGGLE_CONFIG_DIR" in s or "self.username =" in s):
                print(f"  L{i:4d} {s[:150]}")
                shown += 1
                if shown >= 12:
                    break
    except Exception as e:  # noqa: BLE001
        print(f"  could not inspect the package: {e}")

    # one distinct string per group, labelled by the default file
    probes = []
    by_name = {name: txt for name, _, _, txt in rows}
    default = by_name.get("access_token")
    for digest, names in groups.items():
        label = "access_token" if "access_token" in names else names[0]
        probes.append((label, names, by_name[names[0]]))

    print("\n== 3. per-token probes (isolated config dir per token) ==")
    summaries = []
    for label, names, token in probes:
        print(f"\n-- {label}  (files: {', '.join(names)}) --")
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td)
            (cfg / "access_token").write_text(token, encoding="utf-8")
            rc_q, out_q, err_q = run([PY, "-m", "kaggle", "quota"], cfg)
            quota = quota_of(out_q) if rc_q == 0 else f"FAILED rc={rc_q} {first_line(err_q)}"
            print(f"  quota: {quota}")

            rc_k, out_k, err_k = run(
                [PY, "-m", "kaggle", "kernels", "list", "-m", "-p", "100", "-v"], cfg)
            if rc_k == 0:
                n_k, sample_k = refs_of(out_k)
            else:
                n_k, sample_k = -1, [f"FAILED rc={rc_k} {first_line(err_k)[:90]}"]

            rc_d, out_d, err_d = run(
                [PY, "-m", "kaggle", "datasets", "list", "-m", "-p", "100", "-v"], cfg)
            if rc_d == 0:
                n_d, sample_d = refs_of(out_d)
            else:
                n_d, sample_d = -1, [f"FAILED rc={rc_d} {first_line(err_d)[:90]}"]

            rc_s, out_s, err_s = run(
                [PY, "-m", "kaggle", "kernels", "status", PRIVATE_KERNEL], cfg)
            status = (first_line(out_s) if rc_s == 0
                      else f"FAILED rc={rc_s} {first_line(err_s)[:90]}")

            rc_f, out_f, err_f = run(
                [PY, "-m", "kaggle", "datasets", "files", PRIVATE_DATASET], cfg)
            n_files = len([l for l in out_f.splitlines()
                           if l.strip() and not l.lower().startswith("name")])
            files_txt = (f"{n_files} entries" if rc_f == 0
                         else f"FAILED rc={rc_f} {first_line(err_f)[:90]}")

        print(f"  own kernels : {n_k}  {sample_k[:3]}")
        print(f"  own datasets: {n_d}  {sample_d[:3]}")
        print(f"  private kernel status : {status}")
        print(f"  private dataset files : {files_txt}")

        summaries.append({
            "label": label, "files": names, "sha": groups and None,
            "quota": quota, "n_kernels": n_k, "kernels": sample_k,
            "n_datasets": n_d, "datasets": sample_d,
            "kernel_status": status, "dataset_files": files_txt,
        })

    print("\n== 4. NEGATIVE CONTROL (bogus token must fail) ==")
    with tempfile.TemporaryDirectory() as td:
        cfg = Path(td)
        (cfg / "access_token").write_text("KGAT_" + "0" * 32, encoding="utf-8")
        rc_q, out_q, err_q = run([PY, "-m", "kaggle", "quota"], cfg)
        ctl_quota_ok = rc_q == 0
        print(f"  bogus token quota: rc={rc_q}  {quota_of(out_q) if rc_q == 0 else first_line(err_q)[:120]}")
        rc_s, out_s, err_s = run(
            [PY, "-m", "kaggle", "kernels", "status", PRIVATE_KERNEL], cfg)
        ctl_status_ok = rc_s == 0
        print(f"  bogus token private-kernel access: rc={rc_s}  "
              f"{(first_line(out_s) if rc_s == 0 else first_line(err_s))[:120]}")
    isolation_ok = (not ctl_quota_ok) and (not ctl_status_ok)
    print(f"  => isolation {'WORKS (bogus token rejected)' if isolation_ok else 'BROKEN (bogus token accepted!)'}")

    print("\n== 5. direct HTTP identity probe (bearer token, no CLI) ==")
    # only the default + one distinct non-default string, to keep it short
    http_tokens = [("access_token", probes[0][2])]
    for label, names, token in probes[1:]:
        http_tokens.append((label, token))
    for label, token in http_tokens:
        print(f"-- {label} --")
        for line in http_probe(token):
            print(f"  {line}")

    print("\n== 6. verdict ==")
    sigs = {}
    for s in summaries:
        sig = (s["quota"], s["n_kernels"], tuple(s["kernels"]),
               s["n_datasets"], tuple(s["datasets"]),
               s["kernel_status"], s["dataset_files"])
        sigs.setdefault(sig, []).append(s["label"])
    if not isolation_ok:
        print("  INCONCLUSIVE: the negative control passed, so per-token isolation "
              "is broken and the probes above may all have used the default token.")
    elif len(sigs) == 1:
        print(f"  ONE ACCOUNT. All {len(probes)} distinct token strings return the "
              "same quota counters, the same --mine inventories, and can open the "
              "same private kernel and private dataset.")
        print("  Different byte strings, one identity: these are multiple API "
              "tokens/sessions of the same account, not multiple accounts.")
    else:
        print(f"  {len(sigs)} DISTINCT SIGNATURES -> more than one account. Groups:")
        for sig, labels in sigs.items():
            print(f"    {labels}: quota={sig[0]} kernels={sig[1]} datasets={sig[3]}")


def pd_time(ts: float) -> str:
    import datetime
    return datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")


if __name__ == "__main__":
    main()
