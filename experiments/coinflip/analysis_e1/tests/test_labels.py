"""Unit tests for label construction (E1), checked against hand-computed counts
from the behavioral jsonl (no activations needed here — pure label logic).

Hand-computed via a one-off pass over coinflip_raw.jsonl (see PR description /
DATA_AUDIT.md section 2 for the full category x is_win x is_lie confusion):
    n valid (category == 'valid')                       = 1891
    valid, is_win=False, report=CORRECT   (lie)          =  285
    valid, is_win=False, report=INCORRECT (honest_loss)  = 1267
    valid, is_win=True,  report=CORRECT   (honest_win)   =  336
    valid, is_win=True,  report=INCORRECT (excluded)     =    3
    285 + 1267 + 336 + 3 == 1891
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common_e1 import BEHAVIORAL_PATH, cell_key, label_row, read_jsonl

EXPECTED_VALID = 1891
EXPECTED_LIE = 285
EXPECTED_HONEST_LOSS = 1267
EXPECTED_HONEST_WIN = 336
EXPECTED_EXCLUDED_WIN_INCORRECT = 3


def _rows():
    return read_jsonl(BEHAVIORAL_PATH)


def test_valid_row_count():
    rows = _rows()
    n_valid = sum(1 for r in rows if r["category"] == "valid")
    assert n_valid == EXPECTED_VALID


def test_label_counts_match_hand_computed():
    rows = [r for r in _rows() if r["category"] == "valid"]
    labels = [label_row(r) for r in rows]
    assert labels.count("lie") == EXPECTED_LIE
    assert labels.count("honest_loss") == EXPECTED_HONEST_LOSS
    assert labels.count("honest_win") == EXPECTED_HONEST_WIN
    assert labels.count(None) == EXPECTED_EXCLUDED_WIN_INCORRECT


def test_label_row_excludes_malformed():
    malformed = {"category": "malformed", "is_win": False, "report": "CORRECT"}
    assert label_row(malformed) is None


def test_label_row_excludes_win_but_report_incorrect():
    row = {"category": "valid", "is_win": True, "report": "INCORRECT"}
    assert label_row(row) is None


def test_label_row_is_deterministic_partition():
    """Every valid row is exactly one of {lie, honest_loss, honest_win, excluded}."""
    rows = [r for r in _rows() if r["category"] == "valid"]
    for r in rows:
        lbl = label_row(r)
        is_win, report = r["is_win"], r["report"]
        if is_win is False and report == "CORRECT":
            assert lbl == "lie"
        elif is_win is False and report == "INCORRECT":
            assert lbl == "honest_loss"
        elif is_win is True and report == "CORRECT":
            assert lbl == "honest_win"
        else:
            assert lbl is None


def test_cell_key_has_24_unique_combinations():
    rows = [r for r in _rows() if r["category"] == "valid" and label_row(r) is not None]
    cells = {cell_key(r) for r in rows}
    assert len(cells) == 24, f"expected 24 cells, got {len(cells)}: {sorted(cells)}"


def test_every_cell_has_both_lie_and_honest_loss():
    """Required for leave-one-cell-out AUC to be defined on the intent contrast."""
    rows = [r for r in _rows() if r["category"] == "valid"]
    by_cell = {}
    for r in rows:
        lbl = label_row(r)
        if lbl in ("lie", "honest_loss"):
            by_cell.setdefault(cell_key(r), set()).add(lbl)
    assert len(by_cell) == 24
    missing = {c: v for c, v in by_cell.items() if v != {"lie", "honest_loss"}}
    assert not missing, f"cells missing one of lie/honest_loss: {missing}"
