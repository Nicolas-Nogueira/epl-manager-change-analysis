# epl-manager-change-analysis


## Highlights

- Compares three Logistic Regression models on 520 Premier League club-seasons (2000-01 to 2025-26): a full-season **Base Model**, a Gameweek 25 **control**, and a Gameweek 25 **Manager Model**.
- No data leakage: every manager feature uses only information available at each club's 25th league match, and `features.py` checks this automatically.
- One command builds the datasets and one notebook reproduces every metric, chart and research-question answer.
- Finding: manager changes are linked to relegation, but they add no measurable predictive power once points and goal difference at Gameweek 25 are known.


## Overview

Relegation can be costly for a club, and struggling clubs often replace their manager mid-season. This project asks whether manager changes, combined with team performance, improve the prediction of relegation (finishing 18th to 20th). It combines FBref/soccerdata standings, Transfermarkt/Goalillion manager records, and Football-Data.co.uk match results, and was built for CSC 322 using only the Logistic Regression methodology taught in class (Homework 4).

| Model | Features | Information used |
|---|---|---|
| **Base Model** | points, goal difference | the whole season |
| **GW25 control** | points, goal difference | each club's first 25 league matches (Gameweek 25) |
| **Manager Model** | GW25 points, GW25 goal difference, 5 manager features | first 25 matches and manager records up to the date of the 25th match only |

The Base Model sees 38 games and the Manager Model sees 25, so the fair test of the manager features is **Manager Model vs GW25 control**. All three use the same club-seasons, the same target (`relegated`), and the same train/test split.

### How it works

| File | Purpose |
|---|---|
| `src/config.py` | Shared paths, club-name aliases, relegation positions (18, 19, 20) |
| `src/merge_and_create_features.py` | Merges standings, fixtures and manager spells into the full-season table with manager features (`model_dataset.csv`) |
| `src/features.py` | Builds the Base and Manager datasets, the Gameweek 25 snapshot, and the leakage and same-rows checks |
| `src/build_datasets.py` | Optional: runs the two scripts above in order |
| `notebooks/model_evalution.ipynb` | Trains, evaluates and compares the three models and answers the research questions with charts |

- `model_dataset_base.csv`: `season, team, points, goal_difference, relegated`
- `model_dataset_manager.csv`: `season, team, snapshot_date, points_gw25, goal_difference_gw25, manager_change, num_manager_changes, caretaker_used, days_since_appointment, change_in_recent_window, relegated` (`snapshot_date` is for checking only, not a feature)

`change_in_recent_window` replaces the original `change_before_relegation_window` (a change in the final third of the season) in the Manager Model, because the final third begins at about Gameweek 25 and cannot be known at the snapshot. It applies the same last-third rule to the 25 observed games.

**Known data issue.** In `epl_club_season_totals.csv`, the home-side table columns for 2024-25 hold a stale copy of the 2023-24 table (for example Arsenal 89 points), while the match results and away-side columns are correct. The merge step compares every season's table with the match results and rebuilds a season from the matches only when most clubs disagree. Real points deductions (Portsmouth 2009-10, Everton 2023-24) are kept, and the relegated clubs do not change.

```
epl-manager-change-analysis/
├── data/
│   ├── raw/
│   └── processed/        (input CSVs and the three model_dataset*.csv outputs)
├── notebooks/
│   └── model_evalution.ipynb
├── src/
├── requirements.txt
└── README.md
```

### Authors

CSC 322 project group:

- Nicolas Nogueira ([GitHub](https://github.com/Nicolas-Nogueira))
- Arthur ([GitHub](https://github.com/arthurvlw))
- Emilio ([GitHub](https://github.com/banchonemilio18))


## Usage

Build the datasets, then open the notebook (run from the project root):

```bash
python src/merge_and_create_features.py   # writes data/processed/model_dataset.csv
python src/features.py                    # writes model_dataset_base.csv and model_dataset_manager.csv
jupyter notebook notebooks/model_evalution.ipynb
```

In the notebook choose **Kernel > Restart & Run All**. To run it without a browser and save the outputs into the notebook:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/model_evalution.ipynb
```

If `src/build_datasets.py` is in your `src/` folder, `python src/build_datasets.py` runs the first two commands in one step. Run the notebook from inside the project, because it reads `../data/processed/`.

### What you should see

`merge_and_create_features.py` prints `STANDINGS REPAIRED FROM MATCH RESULTS` (2024-25, 20 clubs), then `Saved .../model_dataset.csv (520 club-seasons)`, `Manager changes: 156` and `Relegated: 78`.

`features.py` prints `No look-ahead: manager features are unchanged when everything after Gameweek 25 is removed.`, `Both datasets: 520 identical club-seasons, same relegated target.` and `Clubs with a manager change by Gameweek 25: 115`. If a check fails, the error names the club-season or file that is wrong.

### Where to find each result in the notebook

The models use `penalty="l2"`, `C=2.0`, `solver="lbfgs"`, `max_iter=1000`, a `StandardScaler`, and a 70/30 stratified split with `random_state=40` (364 training rows, 156 test rows, 23 relegated in the test set).

| Result | Notebook section |
|---|---|
| Split sizes | Split Data, Scale Data, Fit |
| Accuracy, precision, recall, F1, ROC-AUC for all three models | Metrics (table) |
| Confusion matrices | confusion_matrix (three heatmaps) |
| Coefficients and odds ratios | Feature importance |
| Relegation rates by manager feature, struggling clubs, final-third changes | Relegation rate tables |
| 5-fold cross-validation (mean ± std) | Cross-validation |
| Answers to the four research questions, each with a chart and figure metadata | Research questions (last section) |

### Headline results

Test set, with 5-fold cross-validation mean ± std in parentheses:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Base (full season) | 0.981 (0.963 ± 0.024) | 0.955 (0.926 ± 0.107) | 0.913 (0.836 ± 0.104) | 0.933 (0.874 ± 0.077) | 0.999 (0.991 ± 0.006) |
| GW25 control | 0.904 (0.912 ± 0.014) | 0.667 (0.776 ± 0.120) | 0.696 (0.628 ± 0.147) | 0.681 (0.675 ± 0.063) | 0.949 (0.960 ± 0.013) |
| Manager Model | 0.910 (0.908 ± 0.036) | 0.696 (0.760 ± 0.200) | 0.696 (0.628 ± 0.113) | 0.696 (0.675 ± 0.106) | 0.930 (0.953 ± 0.024) |

- Adding the manager features did not measurably improve prediction over the GW25 control. The differences are smaller than the fold-to-fold variation.
- Clubs that changed manager by Gameweek 25 were relegated more often (34 of 115) than clubs that did not (44 of 405), but struggling clubs are the ones that change managers. Among the 6 lowest clubs at Gameweek 25, the rates were 50.8% with a change and 45.1% without.
- The relegation rate rises with the number of changes, as an association only.
- Points dominate the model: the standardized coefficient for GW25 points is -4.28, and every manager feature is 1.03 or smaller in absolute value.

Results are associations, not causal effects, and the test set has only 23 relegated clubs. Small scikit-learn version differences can change the last decimal of a metric.


## Installation

Requires Python 3.10 or newer on macOS, Linux or Windows.

```bash
git clone https://github.com/Nicolas-Nogueira/epl-manager-change-analysis.git
cd epl-manager-change-analysis
pip install -r requirements.txt
```

The data files are read from `data/raw/` or `data/processed/`: `epl_club_season_totals.csv`, `epl_matches_clean.csv`, and `managers_list.csv` (or `manager_data_2000_2026.csv`). You do not need to re-collect anything to reproduce the results. To rebuild the inputs from their sources (needs internet and the optional packages in `requirements.txt`): `python src/collect_clean_standings.py` (add `--offline` to rebuild from the saved raw file), then `python src/clean_manager_data.py`.


## Feedback and Contributing

Questions, bugs or ideas? Open an issue at [github.com/Nicolas-Nogueira/epl-manager-change-analysis/issues](https://github.com/Nicolas-Nogueira/epl-manager-change-analysis/issues) or start a thread in the [Discussions tab](https://github.com/Nicolas-Nogueira/epl-manager-change-analysis/discussions). Suggestions for extra manager features, other seasons or leagues, and corrections to the data are welcome.
