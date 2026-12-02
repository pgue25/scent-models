"""SYNTHETIC vs REAL: does the fake data look like the real Amazon data, and what is the ceiling?

  1. Distributions, synthetic vs real (chart: synthetic/real_vs_synthetic.png)
  2. Oracle ceiling: rank each test person's perfumes by the TRUE utility (answer key)
  3. Persona recovery: do quiz clusters find the personas the generator used?
  4. Independence: no model script or shared module reads the answer key or the generator
This is the only script allowed to read data/synthetic_truth_*.csv.
Run from the repo root:  python synthetic/check.py
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from shared.data import DATA, load_amazon, load_synthetic, QUIZ_ITEMS
from shared.evaluate import ranking_table

HERE = Path(__file__).parent
real, _ = load_amazon()
syn, top, quiz = load_synthetic()


def describe(df):
    per = df.groupby("user_id").rating
    pop = df.parent_asin.value_counts()
    return {
        "share 5 stars": (df.rating == 5).mean(), "share 4 stars": (df.rating == 4).mean(),
        "share 3 stars": (df.rating == 3).mean(), "share 1-2 stars": (df.rating <= 2).mean(),
        "sd of person averages": per.mean().std(), "average sd within a person": per.std().mean(),
        "share of people giving only 4-5": (per.min() >= 4).mean(),
        "ratings per person, median": per.size().median(), "ratings per person, mean": per.size().mean(),
        "share of ratings on the 50 most-rated perfumes": pop.head(50).sum() / len(df),
        "corr(stars, Fragrantica rating)": df.rating.corr(df.fra_rating),
    }


print("SYNTHETIC vs REAL check")
print("=== 1. Distributions ===")
t = pd.DataFrame({"real Amazon": describe(real), "synthetic": describe(syn)})
print(t.round(3).to_string())
print("Calibrated: star shares, person-average spread, ratings per person, popularity, corr with Fragrantica.")
print("Not calibrated (no real target): quiz answers, persona structure, how much taste drives stars.")

fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
w = 0.4; stars = np.arange(1, 6)
ax[0].bar(stars - w / 2, real.rating.value_counts(normalize=True).sort_index(), w, label="real", color="#888")
ax[0].bar(stars + w / 2, syn.rating.value_counts(normalize=True).sort_index(), w, label="synthetic", color="#2a5")
ax[0].set_title("Share of each star"); ax[0].set_xlabel("stars"); ax[0].legend()
bins = np.linspace(1, 5, 17)
for d, lab, c in [(real, "real", "#888"), (syn, "synthetic", "#2a5")]:
    ax[1].hist(d.groupby("user_id").rating.mean(), bins, density=True, alpha=0.55, label=lab, color=c)
    ax[2].hist(d.groupby("user_id").rating.std(), np.linspace(0, 2, 17), density=True, alpha=0.55, label=lab, color=c)
ax[1].set_title("Person's average stars"); ax[1].set_xlabel("stars")
ax[2].set_title("Spread of stars within a person"); ax[2].set_xlabel("sd of stars")
for a in ax[1:]:
    a.set_yticks([])
fig.tight_layout(); fig.savefig(HERE / "real_vs_synthetic.png", dpi=150)

quiz_long = quiz[[f"quiz_{s}" for s in QUIZ_ITEMS.values()]]
print("\nquiz answers (synthetic only): mean %.2f, share of 6s %.2f, share of 1s %.2f"
      % (quiz_long.stack().mean(), (quiz_long == 6).to_numpy().mean(), (quiz_long == 1).to_numpy().mean()))
corr = quiz_long.corr().where(~np.eye(9, dtype=bool)).stack()
print("strongest quiz-item correlations:")
print(corr[corr.index.get_level_values(0) < corr.index.get_level_values(1)].sort_values(key=abs, ascending=False).head(4).round(2).to_string())

print("\n=== 2. Oracle ceiling on test people (ranking by the TRUE noise-free utility) ===")
truth = pd.read_csv(DATA / "synthetic_truth_ratings.csv")
te = syn[syn.split == "test"].reset_index(drop=True)
te["true_utility"] = truth.loc[syn.index[syn.split == "test"], "true_utility"].to_numpy()
assert (truth.loc[syn.index[syn.split == "test"], "user_id"].to_numpy() == te.user_id.to_numpy()).all()
oracle, _, n = ranking_table(te.assign(b=te.fra_rating), {"baseline: best-rated perfume": "b", "oracle (true utility)": "true_utility"})
print(oracle.to_string())
print(f"({n} test people.) No model can beat the oracle: the rest is rating noise. A model close to the")
print("oracle on synthetic data would suggest leakage. Compare with the top_liked numbers in")
print("regression/, tree/ and clustering/synthetic/output.txt.")

print("\n=== 3. Persona recovery (diagnostic only) ===")
people = pd.read_csv(DATA / "synthetic_truth_people.csv").set_index("user_id")
Z = StandardScaler().fit_transform(quiz.set_index("user_id").loc[people.index, [f"qc_{s}" for s in QUIZ_ITEMS.values()]])
print("generator personas:", people.persona.value_counts().to_dict())
for k in (2, 3, 4, 5):
    lab = KMeans(k, n_init=10, random_state=0).fit_predict(Z)
    print(f"  k = {k}: adjusted Rand index with the true personas {adjusted_rand_score(people.persona, lab):.2f}  (1 = perfect, 0 = chance)")
lab3 = KMeans(3, n_init=10, random_state=0).fit_predict(Z)
print("k = 3 clusters vs true personas (people):")
print(pd.crosstab(people.persona, lab3).to_string())

print("\n=== 4. Independence: models never read the answer key or the generator ===")
bad = [str(p.relative_to(ROOT)) for d in ("shared", "regression", "tree", "clustering") for p in (ROOT / d).rglob("*.py")
       if any(w in p.read_text() for w in ("synthetic_truth", "true_utility", "import build_synthetic"))]
print("files that do:", bad or "none  (PASS)")
assert not bad
