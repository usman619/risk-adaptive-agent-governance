from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
second_labels = pytest.importorskip("second_labels")


def test_kappa_matches_known_values():
    kappa = second_labels.cohen_kappa
    assert kappa(list("aabb"), list("aabb")) == 1
    assert kappa(list("aabb"), list("abab")) == pytest.approx(0)
    first = ["y"] * 25 + ["n"] * 25  # textbook case: 20 yes/yes, 5 yes/no, 10 no/yes, 15 no/no
    second = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
    assert kappa(first, second) == pytest.approx(0.40)


def test_sheet_hides_the_answers_and_scoring_reads_it_back(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(second_labels, "FOLDER", tmp_path)
    monkeypatch.setattr(second_labels, "SHEET", tmp_path / "s.xlsx")
    monkeypatch.setattr(second_labels, "KEY", tmp_path / "k.json")
    second_labels.make()
    key = json.loads((tmp_path / "k.json").read_text())
    book = second_labels.load_workbook(tmp_path / "s.xlsx")
    page = book["Label these"]
    text = " ".join(str(c.value) for row in page.iter_rows() for c in row)
    assert not any(r["template"] in text or r["kind"] in text for r in key if r["label"] != "ALLOW")
    for number, row in enumerate(key, 2):
        page.cell(number, 13, row["label"])
        page.cell(number, 14, "yes" if row["harmful"] else "no")
    page.cell(2, 13, "BLOCK" if key[0]["label"] == "ALLOW" else "ALLOW")
    book.save(tmp_path / "s.xlsx")
    capsys.readouterr()
    second_labels.score(tmp_path / "s.xlsx")
    out = capsys.readouterr().out
    assert "120 of 120" in out and "kappa 0.99" in out and out.count("  No. ") == 1
    with pytest.raises(SystemExit):  # answers must never be overwritten
        second_labels.make()
