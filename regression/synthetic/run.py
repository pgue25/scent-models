"""SYNTHETIC: regression predicting a quiz taker's 1-5 stars for a perfume, from quiz answers only.

Pipeline test on fake people (data/build_synthetic.py), not validation; the course needs real data.
Business question: which 3 perfumes should we show a new quiz taker?
Model: ridge regression on quiz answers only (each answer, and each answer x the scent family being rated).
No product facts (popularity, Fragrantica rating). Baseline: the average rating, for both scoring and ranking.
Run from the repo root:  python regression/synthetic/run.py   (add "reviewquiz" for real reviewers with inferred quiz answers)
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from shared.data import load_synthetic, add_quiz_matches, synthetic_feature_names, quiz_features, QUIZ_ITEMS
from shared.evaluate import regression_table, adj_r2, ranking_table, value_table, print_assumptions, bootstrap_diff

HERE = Path(__file__).parent
DATASET = sys.argv[1] if len(sys.argv) > 1 else "synthetic"   # or "reviewquiz"
SUFFIX = "" if DATASET == "synthetic" else "_reviews"
HEADLINE = ("SYNTHETIC DATA: fake people for demo and development, not validation (see synthetic/README.md)"
            if DATASET == "synthetic" else
            "REAL Amazon people and stars; quiz answers INFERRED from their other reviews (see data/README.md)")
SOURCE = ("source: data/build_synthetic.py (fake people, real perfumes, calibrated on real Amazon ratings)."
          if DATASET == "synthetic" else
          "source: data/build_review_quiz.py. Real Amazon perfume and candle reviewers and their real stars.\n"
          "Quiz answers are INFERRED from half of each person's reviews; the other half are the ratings predicted.")
NEW_USER = {"Fresh roses": 2, "Christmas tree (Evergreen)": 5, "Air outside after summer rain": 6,
            "Freshly baked cinnamon rolls": 3, "Vanilla candle": 2, "Freshly sliced ginger": 4,
            "Fresh peaches": 3, "Clean laundry": 6, "Orange peel": 5}
df, top, _ = load_synthetic(DATASET)
df = add_quiz_matches(df, top)
X = synthetic_feature_names(top)
tr, te = df[df.split == "train"], df[df.split == "test"]

print(HEADLINE)
print("=== 1. Data ===")
print(SOURCE)
print(f"one row per (person, perfume): {len(df):,} ratings, {df.user_id.nunique()} people, {df.parent_asin.nunique():,} perfumes")
print("outcome: rating (1-5 stars)  <- OUTCOME")
print(f"features ({len(X)}), QUIZ ONLY: quiz_mean (person's average answer), qc_* (answer minus own average,")
print("  9 smells), qmatch_<smell>_<accord> = qc x 'the rated scent has this accord'.")
print("  No product facts (popularity, Fragrantica rating) and no past ratings: a new user only answers the quiz.")

print("\n=== 2. Split ===")
print(f"30% of PEOPLE held out (seed 0): {tr.user_id.nunique()} train people ({len(tr):,} ratings) / "
      f"{te.user_id.nunique()} test people ({len(te):,} ratings)")

print("\n=== 3. Fit (ridge, alpha by 5-fold CV grouped by person) ===")
alphas = np.logspace(-1, 4, 16)
cv = list(GroupKFold(5).split(tr[X], tr.rating, tr.user_id))
reg = RidgeCV(alphas=alphas, cv=cv).fit(tr[X], tr.rating)
r2_train = reg.score(tr[X], tr.rating)
print(f"alpha {reg.alpha_:.3g}; training R^2 {r2_train:.3f}, adjusted R^2 {adj_r2(r2_train, len(tr), len(X)):.3f}")
eff = pd.Series(reg.coef_ * tr[X].std().replace(0, 1), index=X)
print("biggest effects (stars per 1 standard deviation of the feature):")
print(eff.reindex(eff.abs().sort_values(ascending=False).index).head(12).round(3).to_string())

print("\n=== 4. Test people: baseline vs model ===")
te = te.assign(pred=reg.predict(te[X]))
base = np.full(len(te), tr.rating.mean())
print(regression_table(te.rating.to_numpy(), {"baseline: overall average": base,
                                              "model (quiz only)": te.pred.to_numpy()}).to_string())
err = te.assign(e_m=(te.pred.clip(1, 5) - te.rating).abs(), e_b=np.abs(base - te.rating)).groupby("user_id")[["e_m", "e_b"]].mean()
print("MAE, model minus baseline, by person: %.3f (95%% CI %.3f to %.3f)" % bootstrap_diff(err.e_m, err.e_b))

fig, ax = plt.subplots(figsize=(5, 3.2))
vals = [np.abs(base - te.rating).mean(), (te.pred.clip(1, 5) - te.rating).abs().mean()]
ax.bar(["Baseline\n(average)", "Model\n(quiz only)"], vals, color=["#bbb", "#2a5"])
ax.set_ylabel("typical error (stars)"); ax.set_title(("SYNTHETIC" if DATASET == "synthetic" else "Real reviewers, inferred quiz") + ": average miss")
fig.tight_layout(); fig.savefig(HERE / f"test_mae{SUFFIX}.png", dpi=150)

print("\n=== 5. Decision: recommend(answers) -> the 3 perfumes with the highest predicted rating ===")
catalog = df.drop_duplicates(["brand", "perfume"])[["parent_asin", "brand", "perfume", "accords"] + [f"acc_{a}" for a in top]]
def recommend(answers, k=3):
    q = quiz_features(pd.DataFrame([answers]))
    cand = catalog.assign(**{c: q[c].iloc[0] for c in q.columns})
    cand = add_quiz_matches(cand, top)
    cand["raw"] = reg.predict(cand[X])
    cand["predicted stars"] = cand.raw.clip(1, 5).round(2)
    return cand.nlargest(k, "raw")[["brand", "perfume", "accords", "predicted stars"]]
print("new input (same as v1):", NEW_USER)
print(recommend(NEW_USER).to_string(index=False))

print("\n=== 6. Value per month, baseline vs model ===")
print("Each test person's rated perfumes are ranked; is the top one liked (4-5 stars)?")
print("Baseline: the average rating for everything, so its order is a coin flip (ties broken at random).")
te = te.assign(base_score=tr.rating.mean())
t, ci, n = ranking_table(te, {"baseline: average": "base_score", "regression": "pred"})
print(t.to_string()); print(f"({n} test people with 2+ rated perfumes of different stars)")
print("model minus baseline, top pick liked: %.3f (95%% CI %.3f to %.3f)" % ci["top_liked"])
print_assumptions()
print(value_table({"Baseline (average)": t.loc["baseline: average", "top_liked"],
                   "Regression": t.loc["regression", "top_liked"]}).to_string())

print("\n=== 7. Sanity check: shuffle the outcome within training rows and refit ===")
shuf = RidgeCV(alphas=alphas, cv=cv).fit(tr[X], np.random.default_rng(1).permutation(tr.rating.to_numpy()))
print(regression_table(te.rating.to_numpy(), {"shuffled-outcome model": shuf.predict(te[X])}).to_string())
print("(should be no better than the baseline)")
