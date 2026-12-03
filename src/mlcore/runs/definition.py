"""Print a project's analysis definition in prose (read by the generic skills).

python -m mlcore.runs.definition [--path config/analysis/definition.yaml]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from mlcore.runs.analysis.definition import AnalysisDefinition


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--path", default="config/analysis/definition.yaml")
    args = ap.parse_args(argv)
    print(AnalysisDefinition.load(Path(args.path)).describe())  # noqa: T201
    return 0


if __name__ == "__main__":
    sys.exit(main())
