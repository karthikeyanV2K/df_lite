"""WHY does the CLI fail when the SAME env makes KaggleApi().authenticate() work?

    python runs/_diag_kaggle_cli_vs_api.py

READ-ONLY.
"""
from __future__ import annotations

import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))


def main() -> int:
    from kaggle import api as cli_api          # the module-level instance
    from kaggle.api.kaggle_api_extended import KaggleApi

    print("=" * 74)
    print("TWO INSTANCES, ONE ENVIRONMENT")
    print("=" * 74)
    for k in ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN",
              "KAGGLE_CONFIG_DIR"):
        v = os.environ.get(k)
        print(f"  env {k:<20} = "
              + (f"set ({len(v)} chars)" if v else "NOT SET"))

    print()
    print("A) the module-level instance the CLI uses (kaggle.api)")
    cli_api._load_config()
    print(f"   config keys : {sorted(cli_api.config_values.keys())}")
    print(f"   username    : {cli_api.config_values.get('username')!r}")
    print(f"   key present : {'key' in cli_api.config_values}")

    print()
    print("B) a fresh instance (what worked in the previous test)")
    fresh = KaggleApi()
    fresh._load_config()
    print(f"   config keys : {sorted(fresh.config_values.keys())}")
    print(f"   username    : {fresh.config_values.get('username')!r}")
    print(f"   key present : {'key' in fresh.config_values}")

    print()
    print("C) the difference")
    print(f"   cli_api.config_values is a CLASS attribute? "
          f"{'config_values' in type(cli_api).__dict__}")
    print(f"   type(cli_api).config_values keys: "
          f"{sorted(type(cli_api).config_values.keys())}")
    print(f"   type(cli_api).config_values is cli_api.config_values? "
          f"{type(cli_api).config_values is cli_api.config_values}")
    print(f"   type(cli_api).config_file: {type(cli_api).config_file}")
    print(f"   type(cli_api).config_dir : {type(cli_api).config_dir!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
