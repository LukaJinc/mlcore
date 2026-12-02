"""`python -m mlcore.runs.watch --profile config/runs/profile.yaml [--dry-run]`: one tick."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from mlcore.runs.cli import load_env, watch_tick
from mlcore.runs.profile import load_profile


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=watch_tick.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--profile", default="config/runs/profile.yaml")
    ap.add_argument(
        "--dry-run", action="store_true", help="report janitor targets without destroying"
    )
    ap.add_argument("--max-age-days", type=float, default=7.0)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    root = Path.cwd()
    load_env(root)
    return watch_tick(
        load_profile(args.profile, root), dry_run=args.dry_run, max_age_days=args.max_age_days
    )


if __name__ == "__main__":
    sys.exit(main())
