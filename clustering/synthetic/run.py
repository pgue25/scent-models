"""SYNTHETIC clustering: group survey takers into scent personas from their ranking answers,
then recommend each new user what their persona's training members rated highest.

Same data and split as regression/synthetic/run.py: 30% of PEOPLE held out as new users.
Run from the repo root:
    python clustering/synthetic/run.py [none|amazon_max|strong]   (default: all three)
Writes output_<level>.txt and elbow_<level>.png next to this script.
"""
import sys, io, contextlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from shared.data import (load_synthetic_survey, product_average, new_user_rows, FAMILIES, SYNTHETIC_LEVELS)
from shared.clustering import elbow, elbow_k, elbow_chart
from shared.evaluate import ranking_table, value_table, print_assumptions

HERE = Path(__file__).parent
SHARES = [f"share_{f}" for f in FAMILIES]


def persona_scores(train, labels, rows, row_labels):
    """Score each row's product with its persona's taste: for each family, the average stars the
    persona's TRAINING members gave, weighted by how much of the product is that family; plus the
    persona's category average. labels: user_id -> persona for training people."""
    t = train.assign(persona=train.user_id.map(labels))
    out = np.zeros(len(rows))
    for c in np.unique(row_labels):
        g = t[t.persona == c]
        cat_avg = g.groupby("category").rating.mean()
        dev = g.rating - g.category.map(cat_avg)
        fam = np.array([(dev * g[s]).sum() / g[s].sum() for s in SHARES])
        m = row_labels == c
        out[m] = rows.category[m].map(cat_avg).to_numpy() + rows[SHARES][m].to_numpy() @ fam
    return out


def run(level):
    df, survey, feats = load_synthetic_survey(level)
    Q = [c for c in feats.columns if c.startswith("q_")]
    people = feats.set_index("user_id")
    split = df.drop_duplicates("user_id").set_index("user_id").split
    P_tr, P_te = people[split.reindex(people.index) == "train"], people[split.reindex(people.index) == "test"]
    tr, te = df[df.split == "train"].copy(), df[df.split == "test"].copy()

    print(f"SYNTHETIC DATA ({level}): fake survey takers. Demo and development only, NOT validation.")
    print("\n=== 1. Data ===")
    print(f"source: data/synthetic_{level}_survey.csv; one row per person ({len(people)}), "
          f"12 inputs = points for each ranking answer (3 = ranked 1st ... 0 = ranked 4th)")
    print("no outcome for the grouping itself; the outcome used to score recommendations is stars 1-5")

    print("\n=== 2. Split ===")
    print(f"30% of PEOPLE held out (seed 0): {len(P_tr)} train / {len(P_te)} test people")

    print("\n=== 3. Fit (k-means; k from the train elbow, test scored on the TRAINED centers) ===")
    curve = elbow(P_tr[Q].to_numpy(float), P_te[Q].to_numpy(float))
    k_tr, k_te = elbow_k({k: v[0] for k, v in curve.items()}), elbow_k({k: v[1] for k, v in curve.items()})
    elbow_chart(curve, f"SYNTHETIC ({level}): survey personas", HERE / f"elbow_{level}.png")
    print("k: train / test avg squared distance  " + "  ".join(f"{k}: {a:.2f}/{b:.2f}" for k, (a, b) in curve.items()))
    print(f"elbow: train k = {k_tr}, test k = {k_te}")
    k = k_tr
    km = KMeans(k, n_init=10, random_state=0).fit(P_tr[Q])
    lab_tr = pd.Series(km.labels_, index=P_tr.index)
    sil = silhouette_score(P_tr[Q], km.labels_) if k > 1 else float("nan")
    # stability: refit on two random halves of the training people, compare labels on all of them
    rng = np.random.default_rng(0); half = rng.random(len(P_tr)) < 0.5
    a = KMeans(k, n_init=10, random_state=1).fit(P_tr[Q][half]).predict(P_tr[Q])
    b = KMeans(k, n_init=10, random_state=2).fit(P_tr[Q][~half]).predict(P_tr[Q])
    print(f"k = {k}: silhouette {sil:.2f}; stability (agreement of two half-sample fits, adjusted Rand) {adjusted_rand_score(a, b):.2f}")
    prof = P_tr[[f"pref_{f}" for f in FAMILIES]].groupby(lab_tr).mean()
    prof["share of people"] = lab_tr.value_counts(normalize=True).sort_index()
    prof["% male"] = P_tr["gender=Male"].groupby(lab_tr).mean()
    print("personas (average family preference, -1.5 = always ranked last, +1.5 = always first):")
    print(prof.round(2).to_string())

    print("\n=== 4. Test people: recommend by persona ===")
    lab_te = pd.Series(km.predict(P_te[Q]), index=P_te.index)
    te["persona"] = te.user_id.map(lab_te).to_numpy()
    te["score"] = persona_scores(tr, lab_tr, te, te.persona.to_numpy())
    te["one_group"] = persona_scores(tr, lab_tr * 0, te, np.zeros(len(te), int))
    te["base_best"] = product_average(tr, te)
    t, ci, n = ranking_table(te, {"baseline: one group": "one_group", "personas": "score"})
    t2, ci2, _ = ranking_table(te, {"baseline: best-rated product": "base_best", "personas": "score"})
    t = pd.concat([t2.iloc[:1], t])
    print(t.to_string()); print(f"people scored: {n}")
    for m, (d, lo, hi) in ci.items():
        print(f"  {m}: personas minus one group {d:+.3f} (95% CI {lo:+.3f} to {hi:+.3f})")
    for m, (d, lo, hi) in ci2.items():
        print(f"  {m}: personas minus best-rated {d:+.3f} (95% CI {lo:+.3f} to {hi:+.3f})")

    print("\n=== 5. Decision: put a new user in a persona, show that persona's top products ===")
    cat = new_user_rows(df)
    c = int(km.predict(cat[Q].iloc[[0]])[0])
    cat["score"] = persona_scores(tr, lab_tr, cat, np.full(len(cat), c))
    print(f"new input: woman, 18-20, ranks the fresh option first in every grid -> persona {c}")
    for cc in ["perfume", "candle"]:
        print(f"  top 3 {cc}s:")
        for _, r in cat[cat.category == cc].nlargest(3, "score").iterrows():
            print(f"    {r['product'][:60]:60s} ({r.tags})")

    print("\n=== 6. Value per month (top pick liked), one-group baseline vs personas ===")
    print_assumptions()
    print(value_table({"Baseline (one group)": t.loc["baseline: one group", "top_liked"],
                       "Personas": t.loc["personas", "top_liked"]}).to_string())

    print("\n=== 7. Sanity check: shuffled persona labels ===")
    sh = pd.Series(np.random.default_rng(1).permutation(lab_tr.to_numpy()), index=lab_tr.index)
    te["sh"] = persona_scores(tr, sh, te, te.persona.to_numpy())
    ts, _, _ = ranking_table(te, {"baseline: one group": "one_group", "shuffled personas": "sh"})
    print(ts.to_string())
    print("(personas with random members should do no better than one group)")


if __name__ == "__main__":
    for level in sys.argv[1:] or SYNTHETIC_LEVELS:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            run(level)
        (HERE / f"output_{level}.txt").write_text(buf.getvalue())
        print(buf.getvalue())
