"""SYNTHETIC regression: predict a new user's stars for a product from their survey answers.

Fake people from data/build_synthetic.py filled out the "Find Your Scent" form and rated 10
perfumes and 10 candles. 30% of PEOPLE are held out: they are new users, seen only through
their survey. Run from the repo root:
    python regression/synthetic/run.py [none|amazon_max|strong]   (default: all three)
Writes output_<level>.txt and test_ranking_<level>.png next to this script.
"""
import sys, io, contextlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from shared.data import (load_synthetic_survey, survey_feature_names, product_average, new_user_rows,
                         FAMILIES, SYNTHETIC_LEVELS)
from shared.evaluate import regression_table, adj_r2, ranking_table, value_table, print_assumptions

HERE = Path(__file__).parent


def run(level):
    df, survey, feats = load_synthetic_survey(level)
    X, X0 = survey_feature_names(feats), survey_feature_names(feats, scent=False)
    tr, te = df[df.split == "train"].copy(), df[df.split == "test"].copy()

    print(f"SYNTHETIC DATA ({level}): fake survey takers. Demo and development only, NOT validation.")
    print("\n=== 1. Data ===")
    print(f"source: data/synthetic_{level}_*.csv (build_synthetic.py); real products from Amazon")
    print(f"{len(df):,} ratings, one row per (person, product); {df.user_id.nunique()} people, "
          f"{df.product_id.nunique():,} products ({(df.category == 'perfume').mean():.0%} perfume rows, rest candles)")
    print("outcome: rating, 1-5 stars  <- OUTCOME")
    print(f"inputs ({len(X)}): survey answers (12 rank points, 4 family preferences), about-you answers,")
    print("        product family shares and category, preference x share matches")

    print("\n=== 2. Split ===")
    print(f"30% of PEOPLE held out (seed 0): {tr.user_id.nunique()} train people / {te.user_id.nunique()} test people "
          f"({len(tr):,} / {len(te):,} ratings). Test people are new users: only their survey is known.")

    print("\n=== 3. Fit (ridge, penalty chosen by 5-fold CV grouped by person) ===")
    cv = list(GroupKFold(5).split(tr[X], tr.rating, tr.user_id)); alphas = np.logspace(-2, 3, 16)
    reg = RidgeCV(alphas=alphas, cv=cv).fit(tr[X], tr.rating)
    reg0 = RidgeCV(alphas=alphas, cv=cv).fit(tr[X0], tr.rating)
    r2 = reg.score(tr[X], tr.rating)
    print(f"penalty {reg.alpha_:.3g}; training R^2 {r2:.3f}, adjusted {adj_r2(r2, len(tr), len(X)):.3f}")
    eff = pd.Series(reg.coef_ * tr[X].std().replace(0, 1), index=X)
    print("biggest effects (stars per 1 sd of the input):")
    print(eff.reindex(eff.abs().sort_values(ascending=False).index).head(8).round(3).to_string())
    print("read: match_<family> > 0 means people who rank a family high on the survey rate products of")
    print("that family higher. 'candle' < 0: candles get fewer stars than perfumes overall.")

    print("\n=== 4. Test people ===")
    te["base_avg"] = tr.rating.mean()
    te["base_best"] = product_average(tr, te)
    te["pred0"], te["pred"] = reg0.predict(te[X0]), reg.predict(te[X])
    print("(a) predicting stars:")
    print(regression_table(te.rating.to_numpy(), {
        "baseline: overall average": te.base_avg.to_numpy(),
        "baseline: product's average (best-rated)": te.base_best.to_numpy(),
        "model without survey grids": te.pred0.to_numpy(),
        "model with survey": te.pred.to_numpy()}).to_string())
    print("(b) ranking each test person's 20 held-out products (what the app does):")
    t, ci, n = ranking_table(te, {"baseline: best-rated product": "base_best",
                                  "model without survey grids": "pred0", "model with survey": "pred"})
    print(t.to_string()); print(f"people scored: {n}")
    for m, (d, lo, hi) in ci.items():
        print(f"  {m}: model with survey minus best-rated baseline {d:+.3f} (95% CI {lo:+.3f} to {hi:+.3f})")
    fig, ax = plt.subplots(figsize=(5, 3.2))
    t["top_liked"].plot.bar(ax=ax, color=["#bbb", "#88a", "#2a5"], rot=0)
    ax.set_xticklabels(["Best-rated\nbaseline", "No survey\ngrids", "With\nsurvey"]); ax.set_ylabel("share of test people")
    ax.set_ylim(0, 1); ax.set_title(f"SYNTHETIC ({level}): top pick liked (4-5 stars)")
    fig.tight_layout(); fig.savefig(HERE / f"test_ranking_{level}.png", dpi=150); plt.close(fig)

    print("\n=== 5. Decision: a new user's top 3 products ===")
    cat = new_user_rows(df)
    cat["pred"] = reg.predict(cat[X])
    print("new input: woman, 18-20, ranks lemon / air after rain / bergamot first (fresh), cedar last")
    for c in ["perfume", "candle"]:
        top3 = cat[cat.category == c].nlargest(3, "pred")
        print(f"  top 3 {c}s:")
        for _, r in top3.iterrows():
            print(f"    {r['product'][:60]:60s} predicted {min(r.pred, 5):.2f} stars  ({r.tags})")

    print("\n=== 6. Value per month (top pick liked), best-rated baseline vs model ===")
    b, m = t.loc["baseline: best-rated product", "top_liked"], t.loc["model with survey", "top_liked"]
    print_assumptions()
    print(value_table({"Baseline (best-rated)": b, "Regression with survey": m}).to_string())

    print("\n=== 7. Sanity check: shuffled outcome ===")
    sh = RidgeCV(alphas=alphas, cv=cv).fit(tr[X], np.random.default_rng(1).permutation(tr.rating.to_numpy()))
    ts, _, _ = ranking_table(te.assign(sh=sh.predict(te[X])), {"baseline": "base_best", "shuffled": "sh"})
    print(ts.to_string())
    print("(a model fit to shuffled stars should do no better than the baseline)")


if __name__ == "__main__":
    for level in sys.argv[1:] or SYNTHETIC_LEVELS:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            run(level)
        (HERE / f"output_{level}.txt").write_text(buf.getvalue())
        print(buf.getvalue())
