from darkscan.text import normalize


def test_strips_numbers_and_collapses_space():
    assert normalize("Only  3 left!") == "Only left!"
    assert normalize("Ends in 09:59:12") == "Ends in"
    assert normalize("1,204 sold") == "sold"


def test_can_keep_digits():
    assert normalize("Only 3 left", strip_digits=False) == "Only 3 left"


def test_unicode_normalized():
    assert normalize("Ｏｎｌｙ ２ left") == "Only left"
