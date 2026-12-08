"""SYNTHETIC decision tree: will a new user like (4-5 stars) a product, from their survey answers.

Same data and split as regression/synthetic/run.py: 30% of PEOPLE held out as new users.
Run from the repo root:
    python tree/synthetic/run.py [none|amazon_max|strong]   (default: all three)
Writes output_<level>.txt and tree_<level>.png next to this script.
"""
import sys, io, contextlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.model_selection import GroupKFold, GridSearchCV
from shared.data import (load_synthetic_survey, survey_feature_names, product_average, new_user_rows,
                         SYNTHETIC_LEVELS)
from shared.evaluate import classification_table, confusion, ranking_table, value_table, print_assumptions

HERE = Path(__file__).parent


def fit_tree(X, y, groups):
    grid = GridSearchCV(DecisionTreeClassifier(class_weight="balanced", min_samples_leaf=50, random_state=0),
                        {"max_depth": [2, 3, 4, 5, 6, 8]}, scoring="balanced_accuracy",
                        cv=list(GroupKFold(5).split(X, y, groups)))
    return grid.fit(X, y).best_estimator_


def run(level):
    df, survey, feats = load_synthetic_survey(level)
    X, X0 = survey_feature_names(feats), survey_feature_names(feats, scent=False)
    tr, te = df[df.split == "train"].copy(), df[df.split == "test"].copy()

    print(f"SYNTHETIC DATA ({level}): fake survey takers. Demo and development only, NOT validation.")
    print("\n=== 1. Data ===")
    print(f"source: data/synthetic_{level}_*.csv; {len(df):,} ratings, one row per (person, product), "
          f"{df.user_id.nunique()} people")
    print(f"outcome: liked = 4-5 stars  <- OUTCOME  ({df.liked.mean():.0%} of ratings are liked)")
    print(f"inputs ({len(X)}): survey answers, about-you answers, product family shares and category, matches")

    print("\n=== 2. Split ===")
    print(f"30% of PEOPLE held out (seed 0): {tr.user_id.nunique()} train / {te.user_id.nunique()} test people")

    print("\n=== 3. Fit (classification tree, depth by 5-fold CV grouped by person, balanced classes, 50+ rows per leaf) ===")
    tree, tree0 = fit_tree(tr[X], tr.liked, tr.user_id), fit_tree(tr[X0], tr.liked, tr.user_id)
    print(f"chosen depth {tree.get_depth()}, {tree.get_n_leaves()} leaves")
    imp = pd.Series(tree.feature_importances_, index=X).sort_values(ascending=False)
    print("most used inputs (share of the tree's improvement):")
    print(imp[imp > 0].head(8).round(3).to_string())
    print("top of the tree:")
    print("\n".join(export_text(tree, feature_names=X, max_depth=2).splitlines()[:16]))
    fig, ax = plt.subplots(figsize=(14, 6))
    plot_tree(tree, feature_names=X, class_names=["not liked", "liked"], max_depth=3, filled=True,
              impurity=False, proportion=True, fontsize=7, ax=ax)
    ax.set_title(f"SYNTHETIC ({level}): will a new user like this product? (top 3 levels)")
    fig.tight_layout(); fig.savefig(HERE / f"tree_{level}.png", dpi=130); plt.close(fig)

    print("\n=== 4. Test people ===")
    y = te.liked.to_numpy()
    te["p"], te["p0"] = tree.predict_proba(te[X])[:, 1], tree0.predict_proba(te[X0])[:, 1]
    te["base_best"] = product_average(tr, te)
    print("(a) liked or not:")
    print(classification_table(y, {"baseline: always 'liked' (most common)": np.ones_like(y),
                                   "tree without survey grids": tree0.predict(te[X0]),
                                   "tree with survey": tree.predict(te[X])}).to_string())
    print("confusion matrix, tree with survey:")
    print(confusion(y, tree.predict(te[X])).to_string())
    print("(b) ranking each test person's 20 held-out products by P(liked):")
    t, ci, n = ranking_table(te, {"baseline: best-rated product": "base_best",
                                  "tree without survey grids": "p0", "tree with survey": "p"})
    print(t.to_string()); print(f"people scored: {n}")
    for m, (d, lo, hi) in ci.items():
        print(f"  {m}: tree with survey minus best-rated baseline {d:+.3f} (95% CI {lo:+.3f} to {hi:+.3f})")
    print("(the tree gives many products the same P(liked); ties are broken at random, averaged)")

    print("\n=== 5. Decision: show a product if P(liked) > 0.5 ===")
    cat = new_user_rows(df)
    cat["p"] = tree.predict_proba(cat[X])[:, 1]
    print("new input: woman, 18-20, ranks the fresh option first in every grid, woody last")
    for c in ["perfume", "candle"]:
        sub = cat[cat.category == c]
        print(f"  {c}s: shows {(sub.p > 0.5).mean():.0%} of {len(sub):,}; highest P(liked) {sub.p.max():.2f} for e.g.:")
        for _, r in sub.sort_values("p", ascending=False).head(3).iterrows():
            print(f"    {r['product'][:60]:60s} ({r.tags})")

    print("\n=== 6. Value per month (top pick liked), best-rated baseline vs tree ===")
    b, m = t.loc["baseline: best-rated product", "top_liked"], t.loc["tree with survey", "top_liked"]
    print_assumptions()
    print(value_table({"Baseline (best-rated)": b, "Tree with survey": m}).to_string())

    print("\n=== 7. Sanity check: shuffled outcome ===")
    sh = fit_tree(tr[X], np.random.default_rng(1).permutation(tr.liked.to_numpy()), tr.user_id)
    print(classification_table(y, {"shuffled-outcome tree": sh.predict(te[X])}).to_string())
    print("(balanced accuracy near 0.5 = it learned nothing, as it should)")


if __name__ == "__main__":
    for level in sys.argv[1:] or SYNTHETIC_LEVELS:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            run(level)
        (HERE / f"output_{level}.txt").write_text(buf.getvalue())
        print(buf.getvalue())
