"""Guards against doc drift: public API must be documented and links must resolve."""

import re
from pathlib import Path

import mlcore.core

DOCS = Path(__file__).resolve().parents[1] / "docs"

# Names that are plumbing rather than concepts; mentioned nowhere on purpose.
UNDOCUMENTED_OK = {"deep_merge", "load_raw_config", "seed_python", "MlcoreError"}


def _all_docs_text() -> str:
    return "\n".join(p.read_text() for p in DOCS.rglob("*.md"))


def test_every_public_core_name_is_documented() -> None:
    text = _all_docs_text()
    missing = [n for n in mlcore.core.__all__ if n not in UNDOCUMENTED_OK and n not in text]
    assert not missing, f"public names missing from docs/: {missing}"


def test_relative_links_resolve() -> None:
    broken = []
    for page in DOCS.rglob("*.md"):
        prose = re.sub(r"```.*?```", "", page.read_text(), flags=re.S)
        for target in re.findall(r"\]\(([^)#]+?)(?:#[^)]*)?\)", prose):
            if "://" in target:
                continue
            if not (page.parent / target).resolve().exists():
                broken.append(f"{page.relative_to(DOCS)} -> {target}")
    assert not broken, broken
