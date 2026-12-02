"""SYNTHETIC: decision tree predicting whether a quiz taker will like a perfume (4-5 stars).

Pipeline test on fake people (data/build_synthetic.py), not validation; the course needs real data.
Business question: should we show this perfume to this new quiz taker?
Model: classification tree on quiz answers only (each answer, and each answer x the scent family being rated).
No product facts. Baseline: the most common class; for ranking, the same score for everything (coin flip).
Run from the repo root:  python tree/synthetic/run.py   (add "reviewquiz" for real reviewers with inferred quiz answers)
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from shared.data import load_synthetic, add_quiz_matches, synthetic_feature_names, quiz_features
from shared.evaluate import classification_table, confusion, ranking_table, value_table, print_assumptions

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
print(f"outcome: liked = rating 4 or 5  <- OUTCOME   (share liked {df.liked.mean():.3f})")
print(f"features ({len(X)}), QUIZ ONLY, same as the regression: quiz_mean, qc_*, qmatch_* (no popularity or Fragrantica rating)")
print("  (a tree without the qmatch_* interactions mostly splits on quiz_mean and ranks perfumes little better than the baseline)")

print("\n=== 2. Split ===")
print(f"30% of PEOPLE held out (seed 0): {tr.user_id.nunique()} train people ({len(tr):,} rows) / "
      f"{te.user_id.nunique()} test people ({len(te):,} rows)")

print("\n=== 3. Fit (depth and leaf size by 5-fold CV grouped by person, scored on balanced accuracy) ===")
grid = GridSearchCV(DecisionTreeClassifier(class_weight="balanced", random_state=0),
                    {"max_depth": [2, 3, 4, 5, 6], "min_samples_leaf": [25, 50, 100, 200]},
                    cv=GroupKFold(5), scoring="balanced_accuracy").fit(tr[X], tr.liked, groups=tr.user_id)
tree = grid.best_estimator_
print(f"chosen: depth {tree.max_depth}, min leaf {tree.min_samples_leaf} (classes weighted so 'not liked' counts as much as 'liked')")
imp = pd.Series(tree.feature_importances_, index=X).sort_values(ascending=False)
print("feature importance:"); print(imp[imp > 0].head(12).round(3).to_string())
small = DecisionTreeClassifier(class_weight="balanced", max_depth=3, min_samples_leaf=tree.min_samples_leaf,
                               random_state=0).fit(tr[X], tr.liked)
print("depth-3 version (for the chart):"); print(export_text(small, feature_names=X, decimals=2))
fig, ax = plt.subplots(figsize=(11, 5))
plot_tree(small, feature_names=X, class_names=["not liked", "liked"], filled=True, impurity=False, fontsize=7, ax=ax)
fig.tight_layout(); fig.savefig(HERE / f"tree{SUFFIX}.png", dpi=150)

print("\n=== 4. Test people: baseline vs tree ===")
y, p = te.liked.to_numpy(), tree.predict(te[X])
majority = int(tr.liked.mean() >= 0.5)
print(classification_table(y, {"baseline: most common class (liked)": np.full(len(y), majority), "tree": p}).to_string())
print("tree confusion matrix (test):"); print(confusion(y, p).to_string())
print(f"accuracy: training {(tree.predict(tr[X]) == tr.liked).mean():.3f} vs test {(p == y).mean():.3f}")
print(f"The baseline is right {y.mean():.0%} of the time by always saying 'liked'; balanced accuracy shows")
print("whether the tree tells the two classes apart (0.5 = coin).")

print("\n=== 5. Decision: recommend(answers) -> the 3 perfumes with the highest P(liked) ===")
catalog = df.drop_duplicates(["brand", "perfume"])[["parent_asin", "brand", "perfume", "accords"] + [f"acc_{a}" for a in top]]
def recommend(answers, k=3):
    q = quiz_features(pd.DataFrame([answers]))
    cand = add_quiz_matches(catalog.assign(**{c: q[c].iloc[0] for c in q.columns}), top)
    cand["P(liked)"] = tree.predict_proba(cand[X])[:, 1].round(2)
    # many perfumes share a leaf: break ties at random (no product facts)
    return cand.sample(frac=1, random_state=0).sort_values("P(liked)", ascending=False, kind="stable").head(k)[["brand", "perfume", "accords", "P(liked)"]]
print("new input (same as v1):", NEW_USER)
print(recommend(NEW_USER).to_string(index=False))

print("\n=== 6. Value per month, baseline vs tree ===")
te = te.assign(prob=tree.predict_proba(te[X])[:, 1], base_score=0.0)
t, ci, n = ranking_table(te, {"baseline: same score for all": "base_score", "tree": "prob"})
print(t.to_string()); print(f"({n} test people with 2+ rated perfumes of different stars; ties broken at random)")
print("tree minus baseline, top pick liked: %.3f (95%% CI %.3f to %.3f)" % ci["top_liked"])
print_assumptions()
print(value_table({"Baseline (coin flip)": t.loc["baseline: same score for all", "top_liked"],
                   "Tree": t.loc["tree", "top_liked"]}).to_string())

print("\n=== 7. Sanity check: shuffled outcome ===")
sh = DecisionTreeClassifier(class_weight="balanced", max_depth=tree.max_depth, min_samples_leaf=tree.min_samples_leaf,
                            random_state=0).fit(tr[X], np.random.default_rng(1).permutation(tr.liked.to_numpy()))
print(classification_table(y, {"shuffled-outcome tree": sh.predict(te[X])}).to_string())
print("(balanced accuracy should be about 0.5)")
