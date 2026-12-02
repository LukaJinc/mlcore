"""Download the W&B data artifact into a folder (instances: the work directory).

The artifact stores files under their repo-relative paths, as written by the project's publish
script, so `download(root=...)` restores them in place. When the artifact carries file checksums,
each restored file is verified; a mismatch fails the run (exit 1) rather than train on bad data.

usage: python -m mlcore.runs.instance.fetch_data <entity/project/name:alias> [target_dir]
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from mlcore.runs.data_artifact import verify_download

log = logging.getLogger("fetch_data")


def main(argv: list[str] | None = None) -> int:
    import wandb

    args = sys.argv[1:] if argv is None else argv
    logging.basicConfig(level=logging.INFO, format="[fetch_data] %(message)s")
    ref = args[0]
    root = Path(args[1]) if len(args) > 1 else Path.cwd()
    art = wandb.Api().artifact(ref)
    art.download(root=str(root))
    log.info("restored %s into %s", ref, root)
    if "files" in (art.metadata or {}):
        problems = verify_download(art.metadata, root)
        if problems:
            log.error("CHECKSUM PROBLEMS: %s", problems)
            return 1
        log.info("verified %d files against the artifact checksums", len(art.metadata["files"]))
    else:
        log.warning("artifact has no checksum metadata: not verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
