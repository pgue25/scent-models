"""SYNTHETIC: regression predicting a quiz taker's 1-5 stars for a perfume, from quiz answers only.

Pipeline test on fake people (data/build_synthetic.py), not validation; the course needs real data.
Business question: which 3 perfumes should we show a new quiz taker?
Model: ridge regression on quiz answers, perfume accords and their interactions.
Baseline: the average rating (as the brief defines it).
Run from the repo root:  python regression/synthetic/run.py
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
NEW_USER = {"Fresh roses": 2, "Christmas tree (Evergreen)": 5, "Air outside after summer rain": 6,
            "Freshly baked cinnamon rolls": 3, "Vanilla candle": 2, "Freshly sliced ginger": 4,
            "Fresh peaches": 3, "Clean laundry": 6, "Orange peel": 5}
df, top, _ = load_synthetic()
df = add_quiz_matches(df, top)
X, X_pop = synthetic_feature_names(top), synthetic_feature_names(top, quiz=False)
tr, te = df[df.split == "train"], df[df.split == "test"]

print("SYNTHETIC DATA: fake people for demo and development, not validation (see synthetic/README.md)")
print("=== 1. Data (SYNTHETIC) ===")
print("source: data/build_synthetic.py. Fake people with personas; real Fragrantica-matched perfumes;")
print("star shares, leniency spread, ratings per person and popularity calibrated on the real Amazon data.")
print(f"one row per (person, perfume): {len(df):,} ratings, {df.user_id.nunique()} people, {df.parent_asin.nunique():,} perfumes")
print("outcome: rating (1-5 stars)  <- OUTCOME")
print(f"features ({len(X)}): fra_rating, fra_log_count, acc_* (perfume has accord), quiz_mean (person's average")
print("  answer), qc_* (answer minus own average, 9 smells), qmatch_<smell>_<accord> = qc x accord.")
print("  No past ratings: a new user only answers the quiz.")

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
reg_pop = RidgeCV(alphas=alphas, cv=cv).fit(tr[X_pop], tr.rating)
te = te.assign(pred=reg.predict(te[X]), pred_pop=reg_pop.predict(te[X_pop]))
base = np.full(len(te), tr.rating.mean())
print(regression_table(te.rating.to_numpy(), {"baseline: overall average": base,
                                              "perfume only (no quiz)": te.pred_pop.to_numpy(),
                                              "model (quiz + perfume)": te.pred.to_numpy()}).to_string())
err = te.assign(e_m=(te.pred.clip(1, 5) - te.rating).abs(), e_b=np.abs(base - te.rating)).groupby("user_id")[["e_m", "e_b"]].mean()
print("MAE, model minus baseline, by person: %.3f (95%% CI %.3f to %.3f)" % bootstrap_diff(err.e_m, err.e_b))

fig, ax = plt.subplots(figsize=(5, 3.2))
vals = [np.abs(base - te.rating).mean(), (te.pred_pop.clip(1, 5) - te.rating).abs().mean(), (te.pred.clip(1, 5) - te.rating).abs().mean()]
ax.bar(["Baseline\n(average)", "Perfume only\n(no quiz)", "Model\n(quiz + perfume)"], vals, color=["#bbb", "#88a", "#2a5"])
ax.set_ylabel("typical error (stars)"); ax.set_title("SYNTHETIC test people: average miss")
fig.tight_layout(); fig.savefig(HERE / "test_mae.png", dpi=150)

print("\n=== 5. Decision: recommend(answers) -> the 3 perfumes with the highest predicted rating ===")
catalog = df.drop_duplicates("parent_asin")[["parent_asin", "brand", "perfume", "accords", "fra_rating", "fra_log_count"] + [f"acc_{a}" for a in top]]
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
te = te.assign(base_score=te.fra_rating)
t, ci, n = ranking_table(te, {"baseline: best-rated perfume": "base_score", "regression": "pred"})
print(t.to_string()); print(f"({n} test people with 2+ rated perfumes of different stars)")
print("model minus baseline, top pick liked: %.3f (95%% CI %.3f to %.3f)" % ci["top_liked"])
print_assumptions()
print(value_table({"Baseline (best-rated)": t.loc["baseline: best-rated perfume", "top_liked"],
                   "Regression": t.loc["regression", "top_liked"]}).to_string())

print("\n=== 7. Sanity check: shuffle the outcome within training rows and refit ===")
shuf = RidgeCV(alphas=alphas, cv=cv).fit(tr[X], np.random.default_rng(1).permutation(tr.rating.to_numpy()))
print(regression_table(te.rating.to_numpy(), {"shuffled-outcome model": shuf.predict(te[X])}).to_string())
print("(should be no better than the baseline)")
