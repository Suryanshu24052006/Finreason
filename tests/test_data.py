import pytest

from finreason.data import Example, load_split, train_val_split


def test_load_split_fixture(sample_examples):
    assert len(sample_examples) == 3
    first = sample_examples[0]
    assert first.answer == pytest.approx(0.01639)
    assert first.table[0] == ["", "2019", "2018"]
    assert first.program == "subtract(5829, 5735), divide(#0, 5735)"
    assert first.gold_inds == {
        "table_1": "the net sales of 2019 is $ 5829 ; the net sales of 2018 is $ 5735 ;"
    }


def test_yes_no_answer_kept_as_string(sample_examples):
    assert sample_examples[2].answer == "yes"


def _synthetic(n: int) -> list[Example]:
    return [
        Example(
            id=f"X/{i:03d}",
            pre_text=[],
            table=[],
            post_text=[],
            question="q",
            program="add(1, 1)",
            answer=2.0,
            gold_inds={},
        )
        for i in range(n)
    ]


def test_train_val_split_deterministic():
    examples = _synthetic(100)
    train_a, val_a = train_val_split(examples)
    train_b, val_b = train_val_split(list(reversed(examples)))
    assert [e.id for e in val_a] == [e.id for e in val_b]
    assert [e.id for e in train_a] == [e.id for e in train_b]
    assert (len(train_a), len(val_a)) == (90, 10)
    assert not {e.id for e in train_a} & {e.id for e in val_a}


def test_load_split_skips_records_without_qa(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text('[{"id": "a", "pre_text": [], "post_text": [], "table": []}]')
    assert load_split(path) == []


def test_download_verifies_committed_checksums(tmp_path, monkeypatch):
    from finreason import data

    dest = tmp_path / "finqa"
    dest.mkdir()
    for split in ("train", "dev", "test"):
        (dest / f"{split}.json").write_text("[]")
    reference = tmp_path / "reference.txt"
    reference.write_text("0" * 64 + "  train.json\n")
    monkeypatch.setattr(data, "REFERENCE_CHECKSUMS", reference)
    with pytest.raises(RuntimeError, match="train.json"):
        data.download_finqa(dest)


def test_train_val_split_keeps_pages_together():
    examples = [
        Example(id=f"CO/2019/page_{p}.pdf-{q}", pre_text=[], table=[], post_text=[], question="q",
                program="add(1, 1)", answer=2.0, gold_inds={})
        for p in range(40) for q in range(3)
    ]
    train, val = train_val_split(examples)
    page = lambda e: e.id.rsplit("-", 1)[0]
    assert not {page(e) for e in train} & {page(e) for e in val}
    assert 9 <= len(val) <= 15  # about 10% of questions, whole pages only
