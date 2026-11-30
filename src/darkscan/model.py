"""Two-stage model: (1) is this text a dark pattern? (2) which kind?"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer

from .data import NOT_DARK
from .text import normalize, normalize_many

DEFAULT_MODEL_PATH = Path("models") / "darkscan.joblib"


def has_enough_letters(text: str, minimum: int = 2) -> bool:
    return sum(ch.isalpha() for ch in text) >= minimum


def build_pipeline(strip_digits: bool = True, C: float = 4.0) -> Pipeline:
    """Word + character n-gram TF-IDF into logistic regression.

    Character n-grams (2-5, word-boundary aware) handle typos, ALL CAPS and
    shop-specific spellings ("hurry!!", "SELLING FAST") better than words alone.
    """
    features = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)),
            (
                "char",
                TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2),
            ),
        ]
    )
    return Pipeline(
        [
            (
                "normalize",
                FunctionTransformer(normalize_many, kw_args={"strip_digits": strip_digits}),
            ),
            ("features", features),
            ("clf", LogisticRegression(C=C, max_iter=5000, class_weight="balanced")),
        ]
    )


@dataclass
class Prediction:
    text: str
    score: float
    is_dark: bool
    category: str
    category_confidence: float
    evidence: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "text": self.text,
            "score": round(self.score, 4),
            "is_dark": self.is_dark,
            "category": self.category,
            "category_confidence": round(self.category_confidence, 4),
            "evidence": self.evidence,
        }


@dataclass
class DarkScanModel:
    detector: Pipeline
    categorizer: Pipeline
    threshold: float = 0.5
    strip_digits: bool = True

    @classmethod
    def train(cls, df: pd.DataFrame, threshold: float = 0.5, strip_digits: bool = True) -> DarkScanModel:
        detector = build_pipeline(strip_digits=strip_digits).fit(df["text"], df["label"])
        dark = df[df["label"] == 1]
        categorizer = build_pipeline(strip_digits=strip_digits).fit(dark["text"], dark["category"])
        return cls(detector, categorizer, threshold, strip_digits)

    def predict(self, texts: Sequence[str], with_evidence: bool = True) -> list[Prediction]:
        texts = list(texts)
        if not texts:
            return []
        scores = self.detector.predict_proba(texts)[:, 1]
        # Texts with no words left after normalization ("$68.00", "4/5") carry
        # no wording to judge, so they are never flagged.
        has_words = np.array([has_enough_letters(normalize(t, self.strip_digits)) for t in texts])
        scores = np.where(has_words, scores, 0.0)
        cat_proba = self.categorizer.predict_proba(texts)
        cat_labels = self.categorizer.classes_
        out = []
        for i, text in enumerate(texts):
            is_dark = bool(scores[i] >= self.threshold)
            j = int(np.argmax(cat_proba[i]))
            out.append(
                Prediction(
                    text=text,
                    score=float(scores[i]),
                    is_dark=is_dark,
                    category=str(cat_labels[j]) if is_dark else NOT_DARK,
                    category_confidence=float(cat_proba[i, j]) if is_dark else 0.0,
                    evidence=self.evidence(text) if (with_evidence and is_dark) else [],
                )
            )
        return out

    def evidence(self, text: str, k: int = 3) -> list[str]:
        """Words/phrases that pushed this text towards 'dark pattern'.

        Uses word-level features only (char n-grams are hard to read).
        Contribution = tf-idf value * logistic regression weight.
        """
        union: FeatureUnion = self.detector.named_steps["features"]
        word_vec: TfidfVectorizer = union.transformer_list[0][1]
        coef = self.detector.named_steps["clf"].coef_[0][: len(word_vec.vocabulary_)]
        x = word_vec.transform([normalize(text, self.strip_digits)]).tocoo()
        names = word_vec.get_feature_names_out()
        contrib = sorted(((x.data[n] * coef[c], names[c]) for n, c in enumerate(x.col)), reverse=True)
        # Single stop words ("at", "this") are real signal but useless as an explanation.
        readable = [(v, n) for v, n in contrib if v > 0 and n not in ENGLISH_STOP_WORDS]
        return [name for _, name in readable[:k]]

    def save(self, path: Path | str = DEFAULT_MODEL_PATH) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path: Path | str = DEFAULT_MODEL_PATH) -> DarkScanModel:
        return joblib.load(path)
