# darkscan

**Detect manipulative UX copy in online stores.** darkscan reads the text on a product page and flags
*dark patterns*: fake urgency ("Sale ends in 09:59"), fake scarcity ("Only 2 left!"), activity
pop-ups ("Emma from Denver just bought this") and confirmshaming ("No thanks, I'd rather pay full price").
It also names the type of pattern and shows which words triggered the flag.

```text
$ darkscan scan examples/sample_product_page.html
24 text segments, 6 flagged

 1.00  Scarcity       Hurry, only 2 left in stock!
 1.00  Social Proof   Emma from Denver purchased this 4 minutes ago
 0.99  Urgency        Flash sale ends in 00:14:59 — don't miss out!
 0.99  Misdirection   No thanks, I prefer paying full price
 0.98  Social Proof   17 people are looking at this right now
 0.65  Urgency        Free returns within 30 days.        <- false positive, see Limitations
```

The model is deliberately small (TF-IDF + logistic regression, trains in about 2 seconds on a laptop CPU).
The interesting part of this repo is the **evaluation**: before trusting a 96% F1 score, I checked
what the model is actually learning.

---

## Why this project

Designers ship microcopy every day. Some of it pressures users in ways regulators now target
(the EU Digital Services Act, Art. 25, and the US FTC's 2022 report *Bringing Dark Patterns to Light*).
A tool that flags risky copy during design review is useful, and one that explains *why* is
more useful than a black box.

## Data

[Yada et al. (2022)](https://arxiv.org/abs/2211.06543) built a balanced dataset of 2,356 text segments
from e-commerce sites: 1,178 dark patterns (originally collected by
[Mathur et al., 2019](https://webtransparency.cs.princeton.edu/dark-patterns/)) and 1,178 ordinary
texts from the same sites. See [`data/README.md`](data/README.md) for license and citation.

| Type | n | Example |
|---|---|---|
| Scarcity | 418 | "Only 3 left in stock" |
| Social Proof | 312 | "Someone in Ohio just bought this" |
| Urgency | 210 | "Offer ends in 02:14:55" |
| Misdirection | 195 | "No thanks, I don't want to save" |
| Other (Obstruction, Sneaking, Forced Action) | 43 | merged: too few to learn separately |

## Findings

**1. The dataset has a shortcut: numbers.**
68.3% of dark-pattern texts contain a digit. **0.0%** of the non-dark texts do.
A model that never reads a single word (only length, digit count, caps ratio and punctuation)
already reaches **0.887 F1**. So a high score does not prove the model understands manipulation.

**2. Stripping numbers removes most of the shortcut at almost no cost.**
I added a harmless number to held-out ordinary texts (`Pillowcases & Shams` → `Pillowcases & Shams (12)`)
and measured the change in the dark-pattern score:

| Model | Grouped CV F1 | Score change after adding a number | Texts flipped to "dark" |
|---|---|---|---|
| Raw text | 0.962 ± 0.011 | +0.038 | 1.2% |
| **Digits stripped (darkscan)** | 0.959 ± 0.011 | **+0.005** | **0.2%** |

That's 0.003 F1 for a model that is ~7× less sensitive to numbers. darkscan uses the stripped version.

**3. Page leakage turned out not to matter here.**
Texts from the same page can share wording, so random splits can be optimistic. I compared
random 5-fold CV with folds split by `page_id`: 0.956 vs 0.959 F1. No meaningful gap.
Grouped CV is still the default, because it's the honest one.

**4. Pattern types are easy, except the rare ones.**
Scarcity and Social Proof reach 0.98+ F1. "Other" (43 examples) is the weakest at 0.835.

![Confusion matrix](reports/figures/category_confusion.png)

**5. On new, hand-written copy, accuracy drops to 82%.**
In-distribution numbers say little about real pages, so I wrote a 62-item
[challenge set](data/challenge/challenge_set.csv) of modern UI copy the model has never seen,
including honest text with numbers ("Ships in 3-5 business days").

| Group | n | Accuracy |
|---|---|---|
| Social proof | 7 | 1.00 |
| Honest text with numbers | 16 | 0.88 |
| Scarcity | 7 | 0.86 |
| Urgency | 7 | 0.86 |
| Confirmshaming | 6 | 0.83 |
| Plain UI labels | 12 | 0.83 |
| Sneaking / obstruction / forced action | 6 | **0.33** |

Overall: accuracy 0.820, ROC-AUC 0.915, false positive rate 14%. When a dark pattern is detected,
its type is right 96% of the time.

Full numbers: [`reports/results.md`](reports/results.md). Every number in this README is produced by
`darkscan evaluate`.

## Error analysis

What the model gets wrong, and why:

| Text | Score | Why it fails |
|---|---|---|
| "No thanks" (plain decline button) | 0.98 | In the training data, "no thanks" almost always starts a confirmshaming line. The model learned the phrase, not the shaming. |
| "Item no. 48213" | 0.78 | Same issue: "no" looks like a decline button. |
| "Free returns within 30 days." | 0.65 | "within … days" co-occurs with countdowns. |
| "Create an account to continue checkout" | 0.04 | Forced action is rare in training (4 examples). |
| "Your free trial will automatically convert to a paid plan" | 0.15 | Hidden subscriptions are mostly visual/flow patterns, not text the dataset captured. |

## Limitations

- **Text only.** Many dark patterns are visual (pre-ticked boxes, tiny grey "decline" links) or live in
  the flow (hard-to-cancel subscriptions). darkscan cannot see these.
- **2019 English e-commerce copy.** Patterns and wording have moved on; expect lower accuracy on
  other domains (apps, games, travel) and other languages.
- **The challenge set is small (62 items) and written by me.** Treat its numbers as a sanity check, not a benchmark.
- **A flag is not a legal judgment.** "Only 2 left" is honest if it's true. The model judges wording, not truthfulness.
- **Static HTML only.** Countdown timers and pop-ups injected by JavaScript are missed unless you save the rendered page.

## Quick start

```bash
git clone https://github.com/<your-username>/darkscan.git
cd darkscan
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[app,dev]"

darkscan train                                      # ~2 s, saves models/darkscan.joblib
darkscan predict "Only 1 left - order now" "Add to cart"
darkscan scan examples/sample_product_page.html --report report.html
darkscan evaluate                                   # reproduces reports/ (~13 s)
streamlit run app/streamlit_app.py                  # interactive demo
pytest
```

Python API:

```python
from darkscan import DarkScanModel
from darkscan.data import load_dataset

model = DarkScanModel.train(load_dataset())
model.predict(["Hurry! 3 people are looking at this"])[0].as_dict()
# {'text': ..., 'score': 0.9931, 'is_dark': True, 'category': 'Social Proof', 'evidence': ['hurry', 'people are', 'people']}
```

## How it works

```
HTML page ──► segment into text blocks ──► normalize (NFKC, strip numbers)
                                                   │
                         ┌─────────────────────────┴───────────────────────┐
                         ▼                                                 ▼
             Detector: is it a dark pattern?               Categorizer: which type?
     word 1-2-grams + char 2-5-grams TF-IDF          same features, trained on dark texts only
          → logistic regression (balanced)              → multinomial logistic regression
                         │                                                 │
                         └──────────► score, type, top evidence words ◄────┘
```

- **Segmentation** (`scan.py`): each block element (`p`, `li`, `button`, `a`, …) with its own text becomes one
  segment. Inline tags stay attached, so `Only <b>2</b> left` stays one sentence.
- **Evidence** (`model.py`): for each flagged text, the word n-grams with the largest
  `tf-idf × coefficient` contribution.
- **No-word guard**: segments with fewer than two letters after normalization (`$68.00`, `4/5`) are never flagged.

## Project layout

```
src/darkscan/   text.py  data.py  model.py  scan.py  evaluate.py  cli.py
app/            streamlit_app.py
data/           raw/ec_darkpattern.tsv   challenge/challenge_set.csv
reports/        results.md  metrics.json  figures/
tests/          pytest suite (runs in CI on every push)
examples/       sample_product_page.html (fictional store)
```

## Next steps

- [ ] Fine-tune a small transformer (DistilBERT) and run it through the same shortcut and challenge tests.
- [ ] Browser extension that highlights flagged text on live pages.
- [ ] Add screenshot input: OCR + layout features to catch visual patterns.
- [ ] Grow the challenge set with copy from current apps; get a second annotator and report agreement.

## Credits

- Dataset: Yada, Feng, Matsumoto, Fukushima, Kido & Yamana, *Dark patterns in e-commerce: a dataset and its
  baseline evaluations*, arXiv:2211.06543 (2022). Apache-2.0.
- Original dark pattern corpus and taxonomy: Mathur et al., *Dark Patterns at Scale*, CSCW 2019.

Code: MIT © Kanan Gabilov
