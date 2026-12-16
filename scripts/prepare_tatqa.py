"""Out-of-domain test set: TAT-QA test (gold) arithmetic questions in FinQA's format.

    python scripts/prepare_tatqa.py      # writes data/tatqa/tatqa.json (+ FinQA train.json for few-shot examples)
    python scripts/run_eval.py --system sft --adapter runs/sft-r16-s200/adapter --load-4bit --data data/tatqa --split tatqa
"""

from __future__ import annotations

import json
import shutil
import urllib.request
from pathlib import Path

from finreason.tatqa import to_finqa_records

URL = "https://raw.githubusercontent.com/NExTplusplus/TAT-QA/master/dataset_raw/tatqa_dataset_test_gold.json"
OUT = Path("data/tatqa")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    raw = OUT / "tatqa_dataset_test_gold.json"
    if not raw.exists():
        urllib.request.urlretrieve(URL, raw)
    records, dropped = to_finqa_records(json.loads(raw.read_text(encoding="utf-8")))
    (OUT / "tatqa.json").write_text(json.dumps(records), encoding="utf-8")
    shutil.copy(Path("data/finqa/train.json"), OUT / "train.json")  # few-shot examples come from FinQA train
    print(f"{len(records)} arithmetic questions -> {OUT / 'tatqa.json'} ({dropped} dropped: derivation != answer)")


if __name__ == "__main__":
    main()
