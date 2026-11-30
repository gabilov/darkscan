"""Experiments behind the numbers in the README.

Run with:  python -m darkscan.cli evaluate
Writes:    reports/metrics.json, reports/results.md, reports/figures/*.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    average_precision_score,
    classification_report,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import FunctionTransformer  # noqa: E402

from .data import load_challenge_set, load_dataset  # noqa: E402
from .model import DarkScanModel, build_pipeline  # noqa: E402

SEED = 42
N_SPLITS = 5


# ---------------------------------------------------------------- helpers
def surface_features(texts) -> np.ndarray:
    """Features that know nothing about meaning: length, digits, caps, punctuation."""
    s = pd.Series(list(texts), dtype=str)
    length = s.str.len().clip(lower=1)
    return np.c_[
        np.log1p(length),
        s.str.count(r"\d"),
        s.str.contains(r"\d").astype(int),
        s.str.count(r"[A-Z]") / length,
        s.str.count(r"[!%$£€:]"),
        s.str.split().str.len(),
    ]


def surface_model():
    return make_pipeline(
        FunctionTransformer(surface_features), HistGradientBoostingClassifier(random_state=SEED)
    )


def cross_val_scores(model, X, y, cv, groups=None) -> tuple[dict, np.ndarray]:
    """Per-fold metrics plus out-of-fold probabilities."""
    X, y = pd.Series(X).reset_index(drop=True), pd.Series(y).reset_index(drop=True)
    oof = np.zeros(len(y))
    folds = []
    for tr, te in cv.split(X, y, groups):
        m = clone(model).fit(X.iloc[tr], y.iloc[tr])
        p = m.predict_proba(X.iloc[te])[:, 1]
        oof[te] = p
        pred = (p >= 0.5).astype(int)
        folds.append(
            {
                "f1": f1_score(y.iloc[te], pred, zero_division=0),
                "precision": precision_score(y.iloc[te], pred, zero_division=0),
                "recall": recall_score(y.iloc[te], pred),
                "roc_auc": roc_auc_score(y.iloc[te], p),
                "pr_auc": average_precision_score(y.iloc[te], p),
            }
        )
    summary = {
        k: {"mean": float(np.mean([f[k] for f in folds])), "std": float(np.std([f[k] for f in folds]))}
        for k in folds[0]
    }
    return summary, oof


def fmt(m: dict) -> str:
    return f"{m['mean']:.3f} ± {m['std']:.3f}"


# ---------------------------------------------------------------- experiments
def detection_experiments(df: pd.DataFrame) -> tuple[dict, dict]:
    random_cv = StratifiedKFold(N_SPLITS, shuffle=True, random_state=SEED)
    group_cv = StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=SEED)
    X, y, g = df["text"], df["label"], df["page_id"]

    configs = {
        "Flag everything": DummyClassifier(strategy="constant", constant=1),
        "Surface features only (length, digits, caps)": surface_model(),
        "TF-IDF + LogReg, raw text": build_pipeline(strip_digits=False),
        "TF-IDF + LogReg, digits stripped (darkscan)": build_pipeline(strip_digits=True),
    }
    results, oofs = {}, {}
    for name, model in configs.items():
        res_group, oof = cross_val_scores(model, X, y, group_cv, g)
        results[name] = {"grouped_cv": res_group}
        oofs[name] = oof
    # Leakage check: same model, random split vs split by page.
    res_random, _ = cross_val_scores(build_pipeline(strip_digits=True), X, y, random_cv)
    results["TF-IDF + LogReg, digits stripped (darkscan)"]["random_cv"] = res_random
    return results, oofs


def category_experiment(df: pd.DataFrame, fig_dir: Path) -> dict:
    dark = df[df["label"] == 1].reset_index(drop=True)
    X, y, g = dark["text"], dark["category"], dark["page_id"]
    cv = StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=SEED)
    pred = np.empty(len(y), dtype=object)
    for tr, te in cv.split(X, y, g):
        m = build_pipeline().fit(X.iloc[tr], y.iloc[tr])
        pred[te] = m.predict(X.iloc[te])
    report = classification_report(y, pred, output_dict=True, zero_division=0)

    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    ConfusionMatrixDisplay.from_predictions(
        y,
        pred,
        ax=ax,
        cmap="Reds",
        colorbar=False,
        xticks_rotation=35,
        normalize="true",
        values_format=".2f",
    )
    ax.set_title("Dark pattern type — grouped CV (row-normalized)")
    fig.tight_layout()
    fig.savefig(fig_dir / "category_confusion.png", dpi=160)
    plt.close(fig)
    return {
        "macro_f1": report["macro avg"]["f1-score"],
        "accuracy": report["accuracy"],
        "per_class": {
            k: {"f1": v["f1-score"], "support": int(v["support"])}
            for k, v in report.items()
            if isinstance(v, dict) and k not in {"macro avg", "weighted avg"}
        },
    }


def challenge_experiment(df: pd.DataFrame) -> dict:
    """Train on all data, test on hand-written modern UI copy."""
    ch = load_challenge_set()
    out = {}
    for name, strip in [("raw text", False), ("digits stripped", True)]:
        model = DarkScanModel.train(df, strip_digits=strip)
        preds = model.predict(ch["text"], with_evidence=False)
        ch_pred = np.array([p.is_dark for p in preds]).astype(int)
        ch_score = np.array([p.score for p in preds])
        numeric = (ch["group"] == "neutral_with_numbers").values
        per_group = {}
        for grp, idx in ch.groupby("group").groups.items():
            correct = (ch_pred[idx] == ch.loc[idx, "label"].values).mean()
            per_group[grp] = {"accuracy": float(correct), "n": int(len(idx))}
        dark_idx = ch["label"] == 1
        cat_correct = [
            p.category == c
            for p, c, d in zip(preds, ch["category"], dark_idx, strict=True)
            if d and p.is_dark
        ]
        out[name] = {
            "accuracy": float((ch_pred == ch["label"]).mean()),
            "roc_auc": float(roc_auc_score(ch["label"], ch_score)),
            "mean_score_neutral_with_numbers": float(ch_score[numeric].mean()),
            "f1": float(f1_score(ch["label"], ch_pred)),
            "false_positive_rate": float(ch_pred[~dark_idx].mean()),
            "recall": float(ch_pred[dark_idx].mean()),
            "category_accuracy_on_detected": float(np.mean(cat_correct)) if cat_correct else 0.0,
            "per_group": per_group,
        }
    return out


def pr_curve_figure(df: pd.DataFrame, oofs: dict, fig_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for name, style in [
        ("TF-IDF + LogReg, digits stripped (darkscan)", "-"),
        ("TF-IDF + LogReg, raw text", "--"),
        ("Surface features only (length, digits, caps)", ":"),
    ]:
        p, r, _ = precision_recall_curve(df["label"], oofs[name])
        ax.plot(r, p, style, label=f"{name} (AP={average_precision_score(df['label'], oofs[name]):.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_ylim(0.4, 1.01)
    ax.set_title("Dark pattern detection — out-of-fold, grouped by page")
    ax.legend(fontsize=7.5, loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "pr_curve.png", dpi=160)
    plt.close(fig)


NUMBER_INSERTIONS = ["{t} (12)", "{t} 2", "3 {t}"]


def counterfactual_digit_test(df: pd.DataFrame) -> dict:
    """Add a harmless number to held-out non-dark texts and watch the score.

    "Pillowcases & Shams" -> "Pillowcases & Shams (12)" should stay non-dark.
    flip_rate = share of correctly-cleared texts that become 'dark' after the edit.
    """
    cv = StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=SEED)
    out = {}
    for name, strip in [("raw text", False), ("digits stripped", True)]:
        deltas, flips, cleared = [], 0, 0
        for tr, te in cv.split(df["text"], df["label"], df["page_id"]):
            model = build_pipeline(strip_digits=strip).fit(df["text"].iloc[tr], df["label"].iloc[tr])
            neg = df.iloc[te]
            neg = neg[neg["label"] == 0]["text"].tolist()
            base = model.predict_proba(neg)[:, 1]
            for template in NUMBER_INSERTIONS:
                edited = model.predict_proba([template.format(t=t) for t in neg])[:, 1]
                deltas.extend(edited - base)
                ok = base < 0.5
                cleared += int(ok.sum())
                flips += int(((edited >= 0.5) & ok).sum())
        out[name] = {"mean_score_change": float(np.mean(deltas)), "flip_rate": flips / cleared}
    return out


def shortcut_stats(df: pd.DataFrame) -> dict:
    has_digit = df["text"].str.contains(r"\d")
    return {
        "share_with_digit_dark": float(has_digit[df["label"] == 1].mean()),
        "share_with_digit_not_dark": float(has_digit[df["label"] == 0].mean()),
        "pages_dark": int(df.loc[df["label"] == 1, "page_id"].nunique()),
        "pages_not_dark": int(df.loc[df["label"] == 0, "page_id"].nunique()),
    }


# ---------------------------------------------------------------- report
def write_markdown(m: dict, path: Path) -> None:
    det = m["detection"]
    lines = [
        "# Results",
        "",
        "Generated by `python -m darkscan.cli evaluate`. All CV numbers are mean ± std over "
        f"{N_SPLITS} folds, split by `page_id` unless noted.",
        "",
        "## Detection (dark pattern vs. not)",
        "",
        "| Model | F1 | Precision | Recall | PR-AUC |",
        "|---|---|---|---|---|",
    ]
    for name, r in det.items():
        g = r["grouped_cv"]
        lines.append(
            f"| {name} | {fmt(g['f1'])} | {fmt(g['precision'])} | {fmt(g['recall'])} | {fmt(g['pr_auc'])} |"
        )
    ds = det["TF-IDF + LogReg, digits stripped (darkscan)"]
    lines += [
        "",
        f"Random split F1 for darkscan: {fmt(ds['random_cv']['f1'])} vs grouped {fmt(ds['grouped_cv']['f1'])}.",
        "",
        "## Shortcut check",
        "",
        f"- Dark texts containing a digit: {m['shortcut']['share_with_digit_dark']:.1%}",
        f"- Non-dark texts containing a digit: {m['shortcut']['share_with_digit_not_dark']:.1%}",
        "",
        "Counterfactual test: add a harmless number to held-out non-dark texts "
        "(e.g. `Pillowcases & Shams` -> `Pillowcases & Shams (12)`).",
        "",
        "| Model | Mean score change | Flip rate (cleared -> flagged) |",
        "|---|---|---|",
    ]
    for name, r in m["counterfactual_digits"].items():
        lines.append(f"| {name} | {r['mean_score_change']:+.3f} | {r['flip_rate']:.1%} |")
    lines += [
        "",
        "## Pattern type (dark texts only)",
        "",
        f"Macro F1 {m['category']['macro_f1']:.3f}, accuracy {m['category']['accuracy']:.3f}.",
        "",
        "| Type | F1 | n |",
        "|---|---|---|",
    ]
    for k, v in m["category"]["per_class"].items():
        lines.append(f"| {k} | {v['f1']:.3f} | {v['support']} |")
    lines += [
        "",
        "## Challenge set (hand-written, out of distribution)",
        "",
        "| Model | Accuracy | F1 | ROC-AUC | False positive rate | Recall | Mean score, neutral text with numbers |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, r in m["challenge"].items():
        lines.append(
            f"| {name} | {r['accuracy']:.3f} | {r['f1']:.3f} | {r['roc_auc']:.3f} | "
            f"{r['false_positive_rate']:.3f} | {r['recall']:.3f} | {r['mean_score_neutral_with_numbers']:.3f} |"
        )
    lines += [
        "",
        "Type accuracy on correctly detected dark texts (digits stripped): "
        f"{m['challenge']['digits stripped']['category_accuracy_on_detected']:.3f}",
    ]
    lines += [
        "",
        "Per group accuracy:",
        "",
        "| Group | n | raw text | digits stripped |",
        "|---|---|---|---|",
    ]
    for grp, v in m["challenge"]["digits stripped"]["per_group"].items():
        raw = m["challenge"]["raw text"]["per_group"][grp]["accuracy"]
        lines.append(f"| {grp} | {v['n']} | {raw:.2f} | {v['accuracy']:.2f} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(report_dir: Path | str = "reports") -> dict:
    report_dir = Path(report_dir)
    fig_dir = report_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    df = load_dataset()

    detection, oofs = detection_experiments(df)
    pr_curve_figure(df, oofs, fig_dir)
    metrics = {
        "n_texts": int(len(df)),
        "shortcut": shortcut_stats(df),
        "counterfactual_digits": counterfactual_digit_test(df),
        "detection": detection,
        "category": category_experiment(df, fig_dir),
        "challenge": challenge_experiment(df),
    }
    (report_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_markdown(metrics, report_dir / "results.md")
    return metrics


if __name__ == "__main__":
    run()
