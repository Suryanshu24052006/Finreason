"""Reading a table pasted by a user: Markdown, tab-separated, or CSV (quoted cells keep commas)."""

from __future__ import annotations

import csv
import io


def parse_table_text(text: str) -> list[list[str]]:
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
