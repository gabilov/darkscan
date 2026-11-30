"""Interactive demo.  Run:  streamlit run app/streamlit_app.py"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from darkscan.data import load_dataset
from darkscan.model import DEFAULT_MODEL_PATH, DarkScanModel
from darkscan.scan import extract_segments

st.set_page_config(page_title="darkscan", page_icon="🔍", layout="wide")


@st.cache_resource
def get_model() -> DarkScanModel:
    if DEFAULT_MODEL_PATH.exists():
        return DarkScanModel.load(DEFAULT_MODEL_PATH)
    model = DarkScanModel.train(load_dataset())
    model.save(DEFAULT_MODEL_PATH)
    return model


def results_table(texts: list[str], model: DarkScanModel, only_flagged: bool) -> None:
    preds = [p.as_dict() for p in model.predict(texts)]
    df = pd.DataFrame(preds)
    if df.empty:
        st.info("No text found.")
        return
    flagged = int(df["is_dark"].sum())
    c1, c2 = st.columns(2)
    c1.metric("Text segments", len(df))
    c2.metric("Flagged as dark pattern", flagged)
    if only_flagged:
        df = df[df["is_dark"]]
    df["evidence"] = df["evidence"].apply(", ".join)
    st.dataframe(
        df.sort_values("score", ascending=False)[["text", "category", "score", "evidence"]],
        column_config={
            "score": st.column_config.ProgressColumn("Dark score", min_value=0.0, max_value=1.0),
            "evidence": st.column_config.TextColumn("Why (top words)"),
        },
        hide_index=True,
    )


model = get_model()
st.title("darkscan")
st.caption(
    "Flags manipulative UX copy — fake urgency, scarcity, social proof, confirmshaming — "
    "in e-commerce interfaces. Trained on Yada et al. (2022). Scores are model estimates, not verdicts."
)

with st.sidebar:
    model.threshold = st.slider("Decision threshold", 0.1, 0.9, 0.5, 0.05)
    only_flagged = st.toggle("Show flagged only", value=False)

tab_text, tab_html = st.tabs(["Check UI copy", "Scan a page"])

with tab_text:
    sample = (
        "Only 2 left in stock - order soon!\n"
        "Free returns within 30 days\n"
        "No thanks, I don't like saving money\n"
        "Sarah from Austin just bought this\n"
        "Add to cart"
    )
    text = st.text_area("One piece of UI text per line", sample, height=180)
    if text.strip():
        results_table([t.strip() for t in text.splitlines() if t.strip()], model, only_flagged)

with tab_html:
    st.write("Upload a saved page (File → Save Page As… → HTML only) or paste a URL.")
    upload = st.file_uploader("HTML file", type=["html", "htm"])
    url = st.text_input("…or URL")
    page = None
    if upload is not None:
        page = upload.read().decode("utf-8", errors="ignore")
    elif url:
        try:
            import requests

            resp = requests.get(url, timeout=10, headers={"User-Agent": "darkscan/0.1 (research demo)"})
            resp.raise_for_status()
            page = resp.text
            st.caption("Note: text rendered by JavaScript after load is not visible to this scanner.")
        except Exception as exc:  # noqa: BLE001 - show any fetch error to the user
            st.error(f"Could not fetch page: {exc}")
    if page:
        results_table(extract_segments(page), model, only_flagged)
