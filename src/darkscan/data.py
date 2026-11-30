"""Dataset loading."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = ROOT / "data" / "raw" / "ec_darkpattern.tsv"
CHALLENGE_PATH = ROOT / "data" / "challenge" / "challenge_set.csv"

NOT_DARK = "Not Dark Pattern"
# Obstruction (27), Sneaking (12) and Forced Action (4) are too small to learn
# separately, so they share one bucket.
RARE_CATEGORIES = {"Obstruction", "Sneaking", "Forced Action"}
OTHER = "Other"


def load_dataset(path: Path | str = DATASET_PATH) -> pd.DataFrame:
    """Load the Yada et al. (2022) e-commerce dark pattern dataset.

    Returns columns: page_id, text, label (0/1), category.
    """
    df = pd.read_csv(path, sep="\t")
    df = df.rename(columns={"Pattern Category": "category"})
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() > 0].reset_index(drop=True)
    df["category"] = df["category"].where(~df["category"].isin(RARE_CATEGORIES), OTHER)
    return df[["page_id", "text", "label", "category"]]


def load_challenge_set(path: Path | str = CHALLENGE_PATH) -> pd.DataFrame:
    """Load the hand-written challenge set (see data/challenge/README.md)."""
    return pd.read_csv(path)
