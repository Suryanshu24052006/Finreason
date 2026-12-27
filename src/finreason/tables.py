"""Reading a table pasted by a user, and writing its numbers the way FinQA does."""

from __future__ import annotations

import csv
import io
import re

_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}\b)")


def strip_thousands(text: str) -> str:
    """1,571.7 -> 1571.7. FinQA has no thousands commas, and the trained model miscopies numbers that do."""
    return _THOUSANDS.sub("", text)


def parse_table_text(text: str) -> list[list[str]]:
    """Markdown, tab-separated, or CSV (quoted cells keep commas)."""
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if lines and lines[0].startswith("|"):
        return [
            [cell.strip() for cell in line.strip("|").split("|")]
            for line in lines
            if not set(line) <= set("|-: ")
        ]
    if any("\t" in line for line in lines):
        return [[cell.strip() for cell in line.split("\t")] for line in lines]
    return [[cell.strip() for cell in row] for row in csv.reader(io.StringIO("\n".join(lines)))]
