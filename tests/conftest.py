from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "finqa"


@pytest.fixture
def sample_path() -> Path:
    return FIXTURES / "finqa_sample.json"


@pytest.fixture
def sample_examples(sample_path):
    from finreason.data import load_split

    return load_split(sample_path)


@pytest.fixture
def train_path() -> Path:
    path = DATA_DIR / "train.json"
    if not path.exists():
        pytest.skip("FinQA data not downloaded (python scripts/download_data.py)")
    return path
