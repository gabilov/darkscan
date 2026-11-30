from darkscan.data import OTHER, RARE_CATEGORIES, load_challenge_set, load_dataset


def test_dataset_shape_and_balance():
    df = load_dataset()
    assert len(df) == 2356
    assert set(df["label"]) == {0, 1}
    assert df["label"].mean() == 0.5


def test_rare_categories_merged():
    cats = set(load_dataset()["category"])
    assert OTHER in cats
    assert not cats & RARE_CATEGORIES


def test_challenge_set_is_consistent():
    ch = load_challenge_set()
    assert {"text", "label", "category", "group"} <= set(ch.columns)
    assert (ch.loc[ch["label"] == 0, "category"] == "Not Dark Pattern").all()
    assert not ch["text"].duplicated().any()
