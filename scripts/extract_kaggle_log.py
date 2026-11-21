"""
Pull readable text out of a Kaggle kernel .log file.

Kaggle logs are JSON-ish records with escaped newlines inside a "data" field.
This extracts those fields in order so the notebook's stdout can be read as
plain text. Used to audit generated samples without trusting a summary of them.

Usage:
  python scripts/extract_kaggle_log.py kaggle/out_gen/lm44m-generate.log \
      --out kaggle/out_gen/generations.txt
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

DATA_RE = re.compile(r'"data"\s*:\s*"((?:[^"\\]|\\.)*)"')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("log", type=str)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    raw = Path(args.log).read_text(encoding="utf-8", errors="replace")
    chunks: list[str] = []
    for m in DATA_RE.finditer(raw):
        try:
            chunks.append(json.loads('"' + m.group(1) + '"'))
        except json.JSONDecodeError:
            chunks.append(m.group(1))
    text = "".join(chunks)

    # Kaggle prefixes progress bars; keep only plausible stdout lines.
    lines = []
    for line in text.splitlines():
        if line.startswith((">>>", "[", "params=", "=" * 10, "-" * 10)):
            lines.append(line)
            continue
        lines.append(line)
    body = "\n".join(lines)

    if args.out:
        Path(args.out).write_text(body, encoding="utf-8")
        print(f"wrote {args.out} ({len(body):,} chars, {len(chunks)} records)")
    else:
        print(body)


if __name__ == "__main__":
    main()
