"""`python -m mlcore.runs.skills <name>` prints a generic skill text."""

from __future__ import annotations

import sys

from mlcore.runs.skills import NAMES, text


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1 or args[0] not in NAMES:
        print(f"usage: python -m mlcore.runs.skills {{{'|'.join(NAMES)}}}", file=sys.stderr)  # noqa: T201
        return 2
    print(text(args[0]))  # noqa: T201
    return 0


if __name__ == "__main__":
    sys.exit(main())
