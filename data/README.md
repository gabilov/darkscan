# Data

## `raw/ec_darkpattern.tsv`

Unmodified copy of `dataset/dataset.tsv` from
[yamanalab/ec-darkpattern](https://github.com/yamanalab/ec-darkpattern),
redistributed under the Apache License 2.0 (`raw/LICENSE-APACHE-2.0`).

Columns: `page_id`, `text`, `label` (1 = dark pattern), `Pattern Category`.
2,356 rows, balanced. Dark pattern texts come from Mathur et al. (2019);
non-dark texts were scraped from the same shopping sites.

The only change darkscan makes at load time (`src/darkscan/data.py`) is merging
Obstruction (27), Sneaking (12) and Forced Action (4) into one `Other` class.

```bibtex
@misc{yada2022darkpatterns,
  title         = {Dark patterns in e-commerce: a dataset and its baseline evaluations},
  author        = {Yada, Yuki and Feng, Jiaying and Matsumoto, Tsuneo and Fukushima, Nao and Kido, Fuyuko and Yamana, Hayato},
  year          = {2022},
  eprint        = {2211.06543},
  archivePrefix = {arXiv}
}

@article{mathur2019darkpatterns,
  title   = {Dark Patterns at Scale: Findings from a Crawl of 11K Shopping Websites},
  author  = {Mathur, Arunesh and Acar, Gunes and Friedman, Michael J. and Lucherini, Elena and Mayer, Jonathan and Chetty, Marshini and Narayanan, Arvind},
  journal = {Proceedings of the ACM on Human-Computer Interaction},
  volume  = {3},
  number  = {CSCW},
  year    = {2019}
}
```

## `challenge/challenge_set.csv`

62 hand-written UI texts, never seen in training, used to test behavior on
modern copy. Written for this project, following the Mathur et al. taxonomy.

| group | n | what it tests |
|---|---|---|
| `neutral_with_numbers` | 16 | honest text containing numbers (shortcut check) |
| `neutral_plain` | 12 | ordinary buttons and labels |
| `confirmshaming` | 6 | guilt-tripping decline options (Misdirection) |
| `urgency` | 7 | countdowns, "ends tonight" |
| `scarcity` | 7 | low stock, high demand |
| `social_proof` | 7 | activity notifications |
| `sneaking_obstruction_forced` | 6 | hidden fees, auto-renewals, forced sign-up |

Labels are one person's judgment. Some items are arguable (is "Orders before 2 pm
ship today" urgency?), so clear-cut cases were preferred.
