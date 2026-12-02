"""SYNTHETIC: quiz personas. Cluster quiz takers by their 9 everyday-smell answers, learn which
accords each persona rates above its own normal, and recommend perfumes by persona.

Pipeline test on fake people (data/build_synthetic.py), not validation; the course needs real data.
This is the group's planned app flow: quiz answers -> persona -> top 3 perfumes.
Baseline: one group (everyone gets the same ranking), as the brief defines it.
Run from the repo root:  python clustering/synthetic/run.py   (add "reviewquiz" for real reviewers with inferred quiz answers)
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from shared.data import load_synthetic, quiz_features, QUIZ_ITEMS
from shared.clustering import elbow, elbow_k, elbow_chart
from shared.evaluate import ranking_table, value_table, print_assumptions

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
df, top, quiz = load_synthetic(DATASET)
acc = [f"acc_{a}" for a in top]
Q = [f"qc_{s}" for s in QUIZ_ITEMS.values()]  # answers minus the person's own average answer
people = df.drop_duplicates("user_id").set_index("user_id")
train_ids, test_ids = people.index[people.split == "train"], people.index[people.split == "test"]
scaler = StandardScaler().fit(people.loc[train_ids, Q])
Z_tr, Z_te = scaler.transform(people.loc[train_ids, Q]), scaler.transform(people.loc[test_ids, Q])
tr, te = df[df.split == "train"], df[df.split == "test"]


def accord_scores(rows, labels, K):
    """group x accord: average of (stars - person's own average) over the group's ratings of perfumes
    with that accord. Training rows only."""
    r = rows.assign(dev=rows.rating - rows.groupby("user_id").rating.transform("mean"), g=rows.user_id.map(labels))
    num = r[acc].mul(r.dev, axis=0).groupby(r.g).sum()
    cnt = r[acc].groupby(r.g).sum()
    return (num / cnt.replace(0, np.nan)).fillna(0.0).reindex(range(K), fill_value=0.0)


def score(rows, groups, S):
    """perfume score for each row = sum of its accords' group scores (quiz persona only, no product facts)."""
    return (rows[acc].to_numpy() * S.loc[groups].to_numpy()).sum(axis=1)


print(HEADLINE)
print("=== 1. Data ===")
print(SOURCE)
print(f"one row per person for clustering: {len(people)} people x 9 quiz answers (1-6), each minus the")
print("person's own average answer, standardized. No outcome for clustering itself; the ratings")
print(f"({len(df):,}, 1-5 stars) are used afterwards to learn what each persona likes and to score it.")

print("\n=== 2. Split ===")
print(f"30% of PEOPLE held out (seed 0): {len(train_ids)} train / {len(test_ids)} test people")

print("\n=== 3. Elbow: train, and test recomputed from the trained centers ===")
res = elbow(Z_tr, Z_te)
print(pd.DataFrame(res, index=["train", "test"]).T.round(3).to_string())
k_tr = elbow_k({k: v[0] for k, v in res.items()}); k_te = elbow_k({k: v[1] for k, v in res.items()})
print(f"elbow: train k = {k_tr}, test k = {k_te} -> {'SAME' if k_tr == k_te else 'DIFFERENT'}")
elbow_chart(res, ("SYNTHETIC" if DATASET == "synthetic" else "Review-inferred") + " quiz takers: elbow", HERE / f"elbow{SUFFIX}.png")
sil = {}
for k in range(2, 7):
    sil[k] = silhouette_score(Z_tr, KMeans(k, n_init=10, random_state=0).fit_predict(Z_tr))
    print(f"  silhouette k={k}: {sil[k]:.3f}  (near 0 = groups overlap; above 0.25 = real structure)")

K = k_tr
km = KMeans(K, n_init=10, random_state=0).fit(Z_tr)
lab_tr = pd.Series(km.labels_, index=train_ids)
S = accord_scores(tr, lab_tr, K)
centers = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_), columns=list(QUIZ_ITEMS))
print(f"\n=== 4. Personas (k = {K}) and test people: one group vs personas ===")
for c in range(K):
    q, s = centers.loc[c].sort_values(), S.loc[c].sort_values()
    print(f"  persona {c}: {(lab_tr == c).sum()} people; quiz likes {', '.join(q.index[::-1][:2])}; "
          f"dislikes {', '.join(q.index[:2])}; rates higher: {', '.join(s.index[::-1][:3].str[4:])}")
S1 = accord_scores(tr, pd.Series(0, index=train_ids), 1)
lab_te = pd.Series(km.predict(Z_te), index=test_ids)
tt = te.assign(one_group=score(te, np.zeros(len(te), int), S1), persona=score(te, te.user_id.map(lab_te).to_numpy(), S))
t, ci, n = ranking_table(tt, {"baseline: one group": "one_group", "personas": "persona"})
print(t.to_string()); print(f"({n} test people with 2+ rated perfumes of different stars)")
print("personas minus one group, top pick liked: %.3f (95%% CI %.3f to %.3f)" % ci["top_liked"])

print("\n=== 5. Decision: recommend(answers) -> persona -> 3 perfumes with that persona's favourite accords ===")
catalog = df.drop_duplicates(["brand", "perfume"])
def recommend(answers, k=3):
    z = scaler.transform(quiz_features(pd.DataFrame([answers]))[Q])
    c = int(km.predict(z)[0])
    s = score(catalog, np.full(len(catalog), c), S)
    return c, catalog.assign(score=s).nlargest(k, "score")[["brand", "perfume", "accords"]]
c, rec = recommend(NEW_USER)
print("new input (same as v1):", NEW_USER)
print(f"-> persona {c}"); print(rec.to_string(index=False))

print("\n=== 6. Value per month, baseline vs personas ===")
print("baseline: one group (everyone gets the same ranking), as in section 4")
t2 = t
print_assumptions()
print(value_table({"Baseline (one group)": t2.loc["baseline: one group", "top_liked"],
                   "Personas": t2.loc["personas", "top_liked"]}).to_string())

print("\n=== 7. Sanity check: shuffle which quiz belongs to which training person, refit ===")
perm = pd.Series(np.random.default_rng(1).permutation(lab_tr.to_numpy()), index=train_ids)
S_sh = accord_scores(tr, perm, K)
tt["shuffled"] = score(te, te.user_id.map(lab_te).to_numpy(), S_sh)
t3, _, _ = ranking_table(tt, {"baseline: one group": "one_group", "shuffled personas": "shuffled"})
print(t3.to_string()); print("(shuffled personas should be no better than one group)")
