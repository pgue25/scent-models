"""Retrain the app's model on real ratings, by hand, and replace it only if it does better.

  1. python data/build_app_ratings.py --env-file ../pipai-group-2/.env   (pull the app's ratings)
  2. python export/retrain.py

The newest 30% of real survey takers are held out as test people. A new ridge is fitted on the
fake survey takers (the starting point) plus the older real people, whose rows count REAL_WEIGHT
times as much. On the test people it is compared with the model the app runs now
(export/survey_model.py) and with the no-model product, "show the best-rated product", by how
well each orders a person's own ratings (within-person Spearman; also top_liked, top_is_best).

The new model is exported only if it beats both, and beats the current model by more than chance
(the 95% bootstrap interval of the difference over test people is above 0). It is then refitted on
everyone and written to export/survey_model.py and export/recommender.py; copy those two files
into pipai-group-2/model/ to put it live. Otherwise nothing is written.
"""
import argparse, sys, importlib.util, datetime
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data"))
import numpy as np, pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from shared.data import load_synthetic_survey, load_app_ratings, survey_feature_names, product_average, FAMILIES, DATA
from shared.evaluate import within_person_ranking, bootstrap_diff
import export_model

HERE = Path(__file__).parent
TEST_SHARE = 0.3        # newest share of real people held out
MIN_TEST_PEOPLE = 30    # test people who rated 2+ products with different stars
REAL_WEIGHT = 3         # one real rating counts as much as this many fake ones
METRICS = ["spearman", "top_liked", "top_is_best"]


def fit(df, X, weight):
    cv = list(GroupKFold(5).split(df[X], df.rating, df.user_id))
    return RidgeCV(alphas=np.logspace(-2, 3, 16), cv=cv).fit(df[X], df.rating, sample_weight=weight)


def current_model_scores(test):
    """Predictions of the model the app runs now (the exported pure-Python file)."""
    spec = importlib.util.spec_from_file_location("live_model", HERE / "survey_model.py")
    sm = importlib.util.module_from_spec(spec); spec.loader.exec_module(sm)
    people = {}
    out = []
    for r in test.itertuples():
        if r.user_id not in people:
            ans = {k: test.loc[r.Index, k] for k in ["gender", "age_range", "employment", "wear_frequency"]}
            ans.update({f"{g}_{o}": int(test.loc[r.Index, f"{g}_{o}"]) for g, opts in sm.GRIDS.items() for o in opts})
            people[r.user_id] = sm.person_features(ans)
        out.append(sm.predict_rating(people[r.user_id], r.category, {f: getattr(r, f"share_{f}") for f in FAMILIES}))
    return np.array(out), getattr(sm, "VERSION", "v2")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA), help="folder with app_survey.csv and app_ratings.csv")
    args = ap.parse_args()

    syn, _, feats = load_synthetic_survey(export_model.LEVEL)
    X = survey_feature_names(feats)
    loaded = load_app_ratings(args.data)
    if loaded is None:
        sys.exit("No app data yet. Run data/build_app_ratings.py first.")
    app, survey, _ = loaded
    print(f"1 DATA  starting point: {syn.user_id.nunique()} fake people ({export_model.LEVEL}), {len(syn):,} ratings")
    print(f"        real app users: {len(survey)} survey responses, {len(app)} ratings from {app.user_id.nunique()} people")

    # newest 30% of real people (by when they took the survey) are test people
    when = app.groupby("user_id").created_at.first().sort_values()
    n_test = int(round(len(when) * TEST_SHARE))
    test_ids = set(when.index[len(when) - n_test:])
    app = app.merge(survey, on="user_id", suffixes=("", "_ans")) if "gender" not in app else app
    train_real, test = app[~app.user_id.isin(test_ids)], app[app.user_id.isin(test_ids)].copy()
    scorable = test.groupby("user_id").rating.agg(lambda s: len(s) >= 2 and s.nunique() >= 2).sum()
    print(f"2 SPLIT newest {n_test} real people are test; {scorable} of them rated 2+ products with different stars")
    if scorable < MIN_TEST_PEOPLE:
        print(f"\nNOT ENOUGH DATA: need {MIN_TEST_PEOPLE} scorable test people, have {scorable}. "
              f"Nothing was changed; the app keeps its current model.")
        return

    train = pd.concat([syn, train_real], ignore_index=True)
    weight = np.where(train.user_id.str.startswith("APP"), REAL_WEIGHT, 1.0)
    reg = fit(train, X, weight)
    print(f"3 FIT   ridge on {syn.user_id.nunique()} fake + {train_real.user_id.nunique()} real people "
          f"(real rows weight {REAL_WEIGHT}), penalty {reg.alpha_:.3g}")

    test["s_best_rated"] = product_average(train, test)
    test["s_current"], version = current_model_scores(test)
    test["s_new"] = reg.predict(test[X])
    per = {n: within_person_ranking(test, f"s_{n}") for n in ("best_rated", "current", "new")}
    table = pd.DataFrame({n: p[METRICS].mean() for n, p in per.items()}).T.round(3)
    table.index = ["best-rated (no model)", f"current model ({version})", "retrained"]
    print(f"4 TEST  on {len(per['new'])} real test people (each person's own ratings, higher is better):")
    print(table.to_string())
    d_cur, lo_cur, hi_cur = bootstrap_diff(per["new"].spearman, per["current"].spearman)
    d_base, lo_base, hi_base = bootstrap_diff(per["new"].spearman, per["best_rated"].spearman)
    print(f"        retrained - current:    spearman {d_cur:+.3f}  (95% interval {lo_cur:+.3f} to {hi_cur:+.3f})")
    print(f"        retrained - best-rated: spearman {d_base:+.3f}  (95% interval {lo_base:+.3f} to {hi_base:+.3f})")

    wins = d_base > 0 and lo_cur > 0
    if not wins:
        print("\nKEEP CURRENT MODEL: the retrained model does not clearly beat both. Nothing was changed.")
        return

    # refit on everyone (fake + all real people) and export
    full = pd.concat([syn, app], ignore_index=True)
    w_full = np.where(full.user_id.str.startswith("APP"), REAL_WEIGHT, 1.0)
    reg = fit(full, X, w_full)
    new_version = f"v2-retrained-{datetime.date.today().isoformat()}"
    export_model.write_model(
        X, [float(c) for c in reg.coef_], float(reg.intercept_), reg.alpha_, 0, 0, version=new_version,
        source=(f"{syn.user_id.nunique()} SYNTHETIC survey takers ({export_model.LEVEL}) plus {app.user_id.nunique()} "
                f"real app users ({len(app)} ratings, each counted {REAL_WEIGHT}x)"),
        by="export/retrain.py")
    export_model.write_recommender(export_model.catalog())
    print(f"\nREPLACED: wrote {new_version} to export/survey_model.py and export/recommender.py.")
    print("Copy both into pipai-group-2/model/ and deploy to put it live.")


if __name__ == "__main__":
    main()
