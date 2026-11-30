"""Command line interface.

darkscan train                       # fit and save models/darkscan.joblib
darkscan evaluate                    # reproduce reports/
darkscan predict "Only 2 left!"      # score one or more strings
darkscan scan page.html --report out.html
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .data import load_dataset
from .model import DEFAULT_MODEL_PATH, DarkScanModel


def _load_or_train(path: Path) -> DarkScanModel:
    if path.exists():
        return DarkScanModel.load(path)
    print(f"No model at {path}; training one (takes a few seconds)...", file=sys.stderr)
    model = DarkScanModel.train(load_dataset())
    model.save(path)
    return model


def cmd_train(args) -> None:
    model = DarkScanModel.train(load_dataset(), threshold=args.threshold)
    print(f"Saved model to {model.save(args.model)}")


def cmd_evaluate(args) -> None:
    from .evaluate import run

    metrics = run(args.reports)
    ds = metrics["detection"]["TF-IDF + LogReg, digits stripped (darkscan)"]["grouped_cv"]
    print(f"Grouped CV F1: {ds['f1']['mean']:.3f}  |  wrote {args.reports}/results.md")


def cmd_predict(args) -> None:
    model = _load_or_train(args.model)
    texts = args.text or [line.strip() for line in sys.stdin if line.strip()]
    for p in model.predict(texts):
        if args.json:
            print(json.dumps(p.as_dict(), ensure_ascii=False))
        else:
            tag = f"DARK · {p.category}" if p.is_dark else "ok"
            ev = f"  [{', '.join(p.evidence)}]" if p.evidence else ""
            print(f"{p.score:5.2f}  {tag:<26} {p.text}{ev}")


def cmd_scan(args) -> None:
    from .scan import render_report, scan_file

    model = _load_or_train(args.model)
    preds = scan_file(args.html, model)
    flagged = [p for p in preds if p.is_dark]
    print(f"{len(preds)} text segments, {len(flagged)} flagged\n")
    for p in sorted(flagged, key=lambda p: -p.score):
        print(f"{p.score:5.2f}  {p.category:<14} {p.text}")
    if args.report:
        Path(args.report).write_text(render_report(preds, str(args.html)), encoding="utf-8")
        print(f"\nReport: {args.report}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="darkscan", description=__doc__.split("\n")[0])
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", help="train and save the model")
    p.add_argument("--threshold", type=float, default=0.5)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("evaluate", help="run all experiments, write reports/")
    p.add_argument("--reports", default="reports")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("predict", help="score text (args or stdin, one per line)")
    p.add_argument("text", nargs="*")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("scan", help="scan a saved HTML page")
    p.add_argument("html", type=Path)
    p.add_argument("--report", type=Path, help="write an HTML report here")
    p.set_defaults(func=cmd_scan)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
