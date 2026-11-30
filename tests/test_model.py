import pytest

from darkscan.data import load_dataset
from darkscan.model import DarkScanModel


@pytest.fixture(scope="module")
def model():
    return DarkScanModel.train(load_dataset())


def test_obvious_patterns_flagged(model):
    preds = model.predict(
        [
            "Only 2 left in stock - order soon!",
            "Someone in Chicago just bought this 3 minutes ago",
            "Hurry! Sale ends in 10:00",
        ]
    )
    assert all(p.is_dark for p in preds)
    assert [p.category for p in preds] == ["Scarcity", "Social Proof", "Urgency"]


def test_plain_navigation_not_flagged(model):
    preds = model.predict(["Add to cart", "Write a review", "Read our privacy policy"])
    assert not any(p.is_dark for p in preds)


def test_letterless_text_never_flagged(model):
    assert model.predict(["$68.00", "4/5"])[0].score == 0.0


def test_evidence_is_readable(model):
    pred = model.predict(["Only 1 left in stock"])[0]
    assert pred.evidence and all(isinstance(e, str) for e in pred.evidence)


def test_empty_input(model):
    assert model.predict([]) == []


def test_save_and_load(model, tmp_path):
    path = model.save(tmp_path / "m.joblib")
    again = DarkScanModel.load(path)
    assert again.predict(["Only 1 left"])[0].score == pytest.approx(model.predict(["Only 1 left"])[0].score)
