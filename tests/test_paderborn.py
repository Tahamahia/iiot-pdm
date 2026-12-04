"""The Paderborn test split stays locked unless PDM_UNLOCK_TEST=1."""
import pytest

from pdm.datasets import paderborn as P


def test_test_split_is_locked_by_default(monkeypatch, tmp_path):
    monkeypatch.delenv("PDM_UNLOCK_TEST", raising=False)
    with pytest.raises(P.TestSetLocked):
        P.bearings("test")
    with pytest.raises(PermissionError):           # raised before any file is looked at
        P.load("test", root=tmp_path / "does_not_exist")


@pytest.mark.parametrize("value", ["", "0", "true", "yes", "1 "])
def test_only_exactly_1_unlocks(monkeypatch, value):
    monkeypatch.setenv("PDM_UNLOCK_TEST", value)
    with pytest.raises(P.TestSetLocked):
        P.bearings("test")


def test_dev_split_matches_the_preregistered_lists(monkeypatch):
    monkeypatch.delenv("PDM_UNLOCK_TEST", raising=False)
    dev = P.bearings("dev")
    assert sorted(b for b, y in dev.items() if y == 0) == ["K001", "K002", "K003"]
    assert sorted(b for b, y in dev.items() if y == 1) == ["KI01", "KI03", "KI05", "KI07", "KI08"]
    assert sorted(b for b, y in dev.items() if y == 2) == ["KA01", "KA03", "KA05", "KA06", "KA07", "KA09"]
    cfg = P.split_config()
    test = {b for cls in cfg["test"].values() for b in cls}
    assert not test & set(dev)                      # no bearing in both parts
    assert len(test) == 14 and len(dev) == 14

