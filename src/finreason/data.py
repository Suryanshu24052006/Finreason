"""Loading the FinQA dataset (Chen et al., 2021) and making the validation split."""

from __future__ import annotations

import hashlib
import json
import random
import urllib.request
from dataclasses import dataclass
from pathlib import Path

FINQA_URLS: dict[str, str] = {
    split: f"https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/{split}.json"
    for split in ("train", "dev", "test")
}


# Digests of the FinQA files this project's results were produced with.
REFERENCE_CHECKSUMS = Path(__file__).resolve().parents[2] / "docs" / "finqa_checksums.txt"


@dataclass(frozen=True)
class Example:
    id: str
    pre_text: list[str]
    table: list[list[str]]
    post_text: list[str]
    question: str
    program: str
    answer: float | str
    gold_inds: dict[str, str]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_checksums(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    pairs = (line.split() for line in path.read_text().splitlines() if line.strip())
    return {name: digest for digest, name in pairs}


def download_finqa(dest: Path) -> dict[str, Path]:
    """Download the three FinQA splits once into `dest` and verify their checksums.

    The first download records SHA-256 digests in `dest/CHECKSUMS`; later calls re-verify them,
    so a silently changed upstream file is caught instead of quietly changing the results.
    """
    dest.mkdir(parents=True, exist_ok=True)
    checksum_file = dest / "CHECKSUMS"
    known = _read_checksums(checksum_file)
    reference = _read_checksums(REFERENCE_CHECKSUMS)
    paths: dict[str, Path] = {}
    for split, url in FINQA_URLS.items():
        path = dest / f"{split}.json"
        if not path.exists():
            with urllib.request.urlopen(url, timeout=120) as response:
                path.write_bytes(response.read())
        digest = _sha256(path)
        if path.name in known and known[path.name] != digest:
            raise RuntimeError(f"Checksum mismatch for {path}; delete it and re-download.")
        if path.name in reference and reference[path.name] != digest:
            raise RuntimeError(
                f"{path.name} differs from the file these results were made with "
                f"({REFERENCE_CHECKSUMS.name}); upstream FinQA may have changed."
            )
        known[path.name] = digest
        paths[split] = path
    checksum_file.write_text("".join(f"{d}  {n}\n" for n, d in sorted(known.items())))
    return paths


def _answer(value: object) -> float | str:
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("yes", "no"):
            return text
        return float(text)
    return float(value)  # type: ignore[arg-type]


def load_split(path: Path) -> list[Example]:
    """Read one FinQA split file. Records without a `qa` block are skipped."""
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    examples = []
    for rec in records:
        qa = rec.get("qa")
        if not qa:
            continue
        examples.append(
            Example(
                id=rec["id"],
                pre_text=list(rec.get("pre_text", [])),
                table=[list(row) for row in rec.get("table", [])],
                post_text=list(rec.get("post_text", [])),
                question=qa["question"],
                program=qa["program"],
                answer=_answer(qa["exe_ans"]),
                gold_inds=dict(qa.get("gold_inds", {})),
            )
        )
    return examples


def page_id(example_id: str) -> str:
    """FinQA ids are '<report page>-<question number>'; several questions share one page."""
    return example_id.rsplit("-", 1)[0]


def train_val_split(
    examples: list[Example], val_frac: float = 0.1, seed: int = 42
) -> tuple[list[Example], list[Example]]:
    """Deterministic split that holds out whole report pages, so no validation question shares a
    page (text and table) with a training question. Same result whatever the input order."""
    ordered = sorted(examples, key=lambda e: e.id)
    pages = sorted({page_id(e.id) for e in ordered})
    random.Random(seed).shuffle(pages)
    per_page: dict[str, int] = {}
    for e in ordered:
        per_page[page_id(e.id)] = per_page.get(page_id(e.id), 0) + 1
    target = round(len(ordered) * val_frac)
    val_pages: set[str] = set()
    taken = 0
    for page in pages:
        if taken >= target:
            break
        val_pages.add(page)
        taken += per_page[page]
    train = [e for e in ordered if page_id(e.id) not in val_pages]
    val = [e for e in ordered if page_id(e.id) in val_pages]
    return train, val
