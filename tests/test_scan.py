from darkscan.scan import extract_segments, render_report


def test_inline_tags_stay_in_one_segment():
    html = "<div><p>Hurry, only <strong>2</strong> left!</p><button>Buy</button></div>"
    assert extract_segments(html) == ["Hurry, only 2 left!", "Buy"]


def test_scripts_and_duplicates_removed():
    html = "<script>var a='Only 1 left'</script><p>Sale</p><p>sale</p><style>p{}</style>"
    assert extract_segments(html) == ["Sale"]


def test_direct_text_of_container_kept():
    html = "<div>Flash sale today <p>Shirts</p></div>"
    assert extract_segments(html) == ["Flash sale today", "Shirts"]


def test_report_escapes_html():
    from darkscan.model import Prediction

    p = Prediction("<b>Only 1 left</b>", 0.9, True, "Scarcity", 0.8, ["left"])
    out = render_report([p], "x.html")
    assert "&lt;b&gt;" in out and "<b>Only" not in out
