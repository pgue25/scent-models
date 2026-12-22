# scent-models

Smell Optimizer v2 models (NYU Stern TECH-UB 24, Group 2). Three model families, each run on
each dataset where it makes sense, with shared data loading and scoring.

| | Amazon (real people x perfumes) | Kaggle / Fragrantica (perfumes only) |
|---|---|---|
| regression | predict a person's stars for a perfume | predict a perfume's average rating from its accords |
| decision tree | will this person like (4-5) this perfume | will a perfume average 4.0+ |
| clustering | taste personas of shoppers | scent families of perfumes |
| ordered logit | full 1-5 star distribution per person and perfume | not run (no individual star ratings) |

Kaggle has no per-user data, so its models are about products, not people.

**The live app's model has two steps.** Step 1 is the quiz model (`export/`): it guesses a person's
stars from their quiz answers. Step 2 is the rating correction (`feedback/amazon/`, by Jing Lam): it
adjusts that guess using the person's own ratings, and was fitted on 4,842 real Amazon reviews.

**Synthetic survey takers** (`*/synthetic/`): fake people who fill out the "Find Your Scent"
Google Form and rate real perfumes and candles, learned from the Amazon data where it can be
(see `data/README.md`). For demo and development only; validation needs real responses.

## Run

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python regression/amazon/run.py     # each run.py prints the 7 sections of the brief
.venv/bin/python regression/kaggle/run.py
.venv/bin/python tree/amazon/run.py
.venv/bin/python tree/kaggle/run.py
.venv/bin/python clustering/amazon/run.py
.venv/bin/python clustering/kaggle/run.py
# Amazon with generosity controlled (target = stars minus the person's normal)
.venv/bin/python regression/amazon/run_centered.py
.venv/bin/python tree/amazon/run_centered.py
.venv/bin/python clustering/amazon/run_centered.py
# SYNTHETIC survey takers (demo and development only)
.venv/bin/python data/build_synthetic.py
.venv/bin/python regression/synthetic/run.py   # takes none|amazon_max|strong, default all three
.venv/bin/python export/export_model.py       # writes the app's model files (export/INTEGRATION.md)
# REAL ratings saved by the app: pull them, then retrain by hand (replaces the model only if it wins)
.venv/bin/python data/build_app_ratings.py --env-file ../pipai-group-2/.env
.venv/bin/python export/retrain.py

# ordered logit: P(1..5 stars) from generosity, scent match and popularity
.venv/bin/python ordinal/amazon/run.py

# Step 2, the rating correction: refit, test, and check the weights against shared.json
.venv/bin/python feedback/amazon/run.py
```

Each folder keeps the script's printed output (`output.txt`) and charts. The data files are
committed; `data/build_*.py` rebuild them from the public sources (see `data/README.md`).

## Layout

```
data/            amazon_clean.csv, kaggle_products.csv, build scripts, README (sources and counts)
shared/          data.py (loading + features), evaluate.py (metrics, value), clustering.py (elbow)
regression/      amazon/run.py, kaggle/run.py, synthetic/run.py
tree/            amazon/run.py, kaggle/run.py
clustering/      amazon/run.py, kaggle/run.py
export/          export_model.py -> survey_model.py, recommender.py, INTEGRATION.md for the app (pipai-group-2);
                 retrain.py refits on the app's real ratings and exports only if it beats the current model
feedback/        amazon/run.py -> shared.json (Step 2 weights); feedback.py and personalization.py are
                 the app's scoring code (pipai-group-2)
ordinal/         amazon/run.py (ordered logit; Kaggle skipped: it has only per-perfume averages)
docs/            Amazon data findings
```

## Results so far

See `RESULTS.md`.
