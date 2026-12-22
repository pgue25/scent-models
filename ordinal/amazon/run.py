"""Ordered logit on REAL Amazon fragrance ratings: a full 1-5 star distribution per person and perfume.

Idea: each (person, perfume) has a hidden "liking" score
    y* = b_avg * person_avg + beta * match + g1 * fra_rating + g2 * fra_log_count + noise (logistic)
and four cut points turn y* into stars. P(stars <= k) = F(c_k - x*b), F = logistic curve.
Generous people (high person_avg) are shifted right, so their curve piles up at 5 with a thin
tail toward 1 (skewed left), and the skew differs by person.

Business question: how likely is this person to like (4-5 stars) this perfume?
Baselines: the overall average (as the brief defines it) and the person's own average.
Run from the repo root:  python ordinal/amazon/run.py
"""
import sys
import warnings
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score, log_loss
from statsmodels.miscmodels.ordinal_model import OrderedModel
from shared.data import load_amazon, person_features, person_taste_profiles, cluster_match
from shared.clustering import elbow, elbow_k, elbow_chart
from shared.evaluate import bootstrap_diff, ranking_table, top_pick_liked, value_table, print_assumptions

warnings.filterwarnings("ignore")
HERE = Path(__file__).parent
STARS = np.arange(1, 6)
SHRINK = 3  # pseudo-ratings for the person's-own liked-share baseline

df, top = load_amazon()
df = person_features(df, top)
tr0, te0 = df[df.split == "train"], df[df.split == "test"]

# ---------------------------------------------------------------- personas (k-means on taste)
P_tr = person_taste_profiles(df, top, "train")
P_te = person_taste_profiles(df, top, "test")
curve = elbow(P_tr.to_numpy(), P_te.to_numpy())
K = elbow_k({k: v[0] for k, v in curve.items()})
K_te = elbow_k({k: v[1] for k, v in curve.items()})
elbow_chart(curve, "Taste personas (Amazon): elbow", HERE / "elbow.png")
km = KMeans(K, n_init=10, random_state=0).fit(P_tr)
df = cluster_match(df, top, P_tr, km)
tr, te = df[df.split == "train"], df[df.split == "test"]

BASE = ["person_avg", "fra_rating", "fra_log_count"]
MATCH = [f"match_{a}" for a in top]
SPECS = {
    "A. generosity + product (no scent)": BASE,
    "B. + scent match (total)": BASE + ["match_total"],
    "C. + scent match (20 accords)": BASE + MATCH,
    f"D. + persona match (k={K})": BASE + ["pmatch_total"],
}
MAIN = "B. + scent match (total)"


def fit(cols, y=None):
    m = OrderedModel(tr.rating.to_numpy() if y is None else y, tr[cols].to_numpy(float), distr="logit")
    return m.fit(method="bfgs", maxiter=2000, disp=False)


fits = {name: fit(cols) for name, cols in SPECS.items()}

print("=== 1. Data (REAL) ===")
print("source: Amazon Reviews 2023 (McAuley Lab), fragrance reviews 2003-2023, filtered to reviews about")
print("the smell and matched to Fragrantica accords (Kaggle). See data/README.md.")
print(f"one row per (person, perfume): {len(df):,} ratings, {df.user_id.nunique()} people, {df.parent_asin.nunique():,} perfumes")
print("outcome: rating, 1-5 stars, treated as ORDERED categories  <- OUTCOME  (liked = 4-5 for the app)")
print("inputs (all built from TRAINING ratings only; a training row's own rating is left out):")
print("  person_avg     the person's average stars (generosity)")
print("  match_total    sum over the perfume's accords of the person's taste for that accord")
print("                 (taste = their average stars on that accord minus their own average)")
print("  match_<acc>    the 20 terms of that sum separately")
print(f"  pmatch_total   same, using the taste of the person's persona (k-means, k={K}; the row's own rating")
print("                 is left out when picking the persona, and the person is left out of the persona's taste)")
print("  fra_rating, fra_log_count   the perfume's Fragrantica average rating and log number of ratings")
print("stars, share of all ratings:", ", ".join(f"{k}: {s:.0%}" for k, s in df.rating.value_counts(normalize=True).sort_index().items()))

print("\n=== 2. Split ===")
print(f"30% of each person's ratings held out (seed 0): {len(tr):,} train / {len(te):,} test")
print("person features for test rows use all of that person's training ratings and no test rating.")
print(f"personas: k-means on {len(P_tr)} training taste profiles; elbow train k = {K}, test k = {K_te}"
      f" -> {'SAME' if K == K_te else 'DIFFERENT'} (elbow.png)")

print("\n=== 3. Fit (ordered logit, maximum likelihood) ===")
for name, res in fits.items():
    print(f"{name}: log-likelihood {res.llf:.1f}, AIC {res.aic:.1f}, {len(SPECS[name])} slopes + 4 cut points")
res = fits[MAIN]
names = SPECS[MAIN]
tab = pd.DataFrame({"coef": res.params[:len(names)], "std err": res.bse[:len(names)],
                    "z": res.tvalues[:len(names)], "p": res.pvalues[:len(names)]}, index=names)
print(f"\nmodel {MAIN}: coefficients (log-odds of a higher star per unit of the input)")
print(tab.round(4).to_string())
c = res.model.transform_threshold_params(res.params)[1:-1]
print("cut points c1..c4:", np.round(c, 2))
b = tab.coef
print(f"read: +1 star of personal average -> odds of a higher rating x{np.exp(b['person_avg']):.2f};"
      f" +1 Fragrantica star -> x{np.exp(b['fra_rating']):.2f};")
print(f"      +1 point of scent match (e.g. 1 star of extra liking on one accord) -> x{np.exp(b['match_total']):.2f}"
      f" (p = {tab.p['match_total']:.3f})")
beta, lo95, hi95 = b["match_total"], b["match_total"] - 1.96 * tab["std err"]["match_total"], b["match_total"] + 1.96 * tab["std err"]["match_total"]
print(f"KEY TEST beta(scent match) = {beta:.3f}, 95% CI {lo95:.3f} to {hi95:.3f}")
ra = fits["A. generosity + product (no scent)"]
for name in list(SPECS)[1:]:
    lr = 2 * (fits[name].llf - ra.llf); dfree = len(SPECS[name]) - len(BASE)
    print(f"  likelihood-ratio test, {name} vs A: chi2 = {lr:.2f}, df = {dfree}, p = {stats.chi2.sf(lr, dfree):.3f}")
rd = fits[f"D. + persona match (k={K})"]
print("  (all p-values here are in-sample; section 4 is the held-out check)")
print(f"  persona model: beta(pmatch_total) = {rd.params[3]:.3f} (z = {rd.tvalues[3]:.2f}, p = {rd.pvalues[3]:.3f})")
print("  personas, top accords by average training taste:")
for k in range(K):
    prof = P_tr[km.labels_ == k].mean().sort_values()
    print(f"    persona {k} ({(km.labels_ == k).sum()} people): likes {', '.join(prof.index[-3:][::-1])}; dislikes {', '.join(prof.index[:3])}")

print("\n=== 4. Held-out 30%: baselines vs model ===")
y = te.rating.to_numpy(float); liked = te.liked.to_numpy()
p_all = tr.liked.mean()
grp = tr.groupby("user_id").liked.agg(["sum", "count"])
p_person = te.user_id.map((grp["sum"] + SHRINK * p_all) / (grp["count"] + SHRINK)).to_numpy()
pred_stars = {"baseline: overall average": np.full(len(te), tr.rating.mean()),
              "baseline: person's own average": te.person_avg.to_numpy()}
pred_liked = {"baseline: overall average": np.full(len(te), p_all),
              "baseline: person's own average": p_person}
probs = {}
for name, r in fits.items():
    P = np.asarray(r.model.predict(r.params, exog=te[SPECS[name]].to_numpy(float)))
    probs[name] = P
    pred_stars[name] = P @ STARS
    pred_liked[name] = P[:, 3] + P[:, 4]
tr_med = tr.groupby("user_id").rating.median()
med_star = {"baseline: overall average": np.full(len(te), tr.rating.median()),
            "baseline: person's own average": np.floor(te.user_id.map(tr_med).to_numpy() + 0.5)}
med_star.update({n: (np.cumsum(P, axis=1) >= 0.5).argmax(axis=1) + 1 for n, P in probs.items()})
rows = {}
for name in pred_stars:
    e = pred_stars[name] - y; pl = np.clip(pred_liked[name], 1e-6, 1 - 1e-6)
    auc = roc_auc_score(liked, pl) if np.ptp(pl) > 0 else 0.5
    med = med_star[name]
    rows[name] = {"RMSE": np.sqrt(np.mean(e ** 2)), "MAE": np.mean(np.abs(e)),
                  "MAE (median star)": np.mean(np.abs(med - y)),
                  "log-loss (liked)": log_loss(liked, pl), "AUC (liked)": auc}
res_tab = pd.DataFrame(rows).T
print("predicted stars = sum of k * P(k); P(liked) = P(4) + P(5). Lower RMSE / MAE / log-loss is better, higher AUC.")
print("MAE (median star): predict a whole star, the median (what minimises absolute error). For the baselines")
print("  that is the overall median and the person's median training rating.")
print(res_tab.round(3).to_string())
print(f"test rows {len(te)}, people {te.user_id.nunique()}. 95% bootstrap intervals, resampling people:")
per = te[["user_id"]].copy()
for name in pred_stars:
    per[f"se|{name}"] = (pred_stars[name] - y) ** 2
    per[f"ae|{name}"] = np.abs(pred_stars[name] - y)
    per[f"am|{name}"] = np.abs(med_star[name] - y)
    pl = np.clip(pred_liked[name], 1e-6, 1 - 1e-6)
    per[f"ll|{name}"] = -(liked * np.log(pl) + (1 - liked) * np.log(1 - pl))
pp = per.groupby("user_id").mean()
pairs = [(MAIN, "baseline: person's own average"), (MAIN, "baseline: overall average"),
         (MAIN, "A. generosity + product (no scent)"), (f"D. + persona match (k={K})", "A. generosity + product (no scent)")]
for a, bname in pairs:
    for m, lab in (("se", "squared error"), ("ae", "abs error"), ("am", "abs err (med)"), ("ll", "log-loss")):
        d, lo, hi = bootstrap_diff(pp[f"{m}|{a}"], pp[f"{m}|{bname}"])
        print(f"  {lab:13s} {a[:2]} minus {bname}: {d:+.4f} (95% CI {lo:+.4f} to {hi:+.4f})")

print("\nranking each person's held-out perfumes (what the app does), by expected stars:")
te = te.assign(score_base=te.fra_rating, score_A=pred_stars["A. generosity + product (no scent)"],
               score_B=pred_stars[MAIN])
rt, ci, n_rank = ranking_table(te, {"baseline: perfume's average rating": "score_base",
                                     "A. no scent": "score_A", "B. with scent match": "score_B"})
print(rt.to_string())
print(f"people scored: {n_rank} (2+ held-out perfumes with different stars). Person's own average cannot rank"
      " (same number for all their perfumes).")
for m, (d, lo, hi) in ci.items():
    print(f"  {m}: B minus baseline {d:+.3f} (95% CI {lo:+.3f} to {hi:+.3f})")

# chart 1: predicted vs actual distribution on the test set
act = pd.Series(y).value_counts(normalize=True).reindex(STARS, fill_value=0).to_numpy()
mod = probs[MAIN].mean(axis=0)
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9, 3.4))
w = 0.38
ax.bar(STARS - w / 2, act, w, color="#bbb", label="actual")
ax.bar(STARS + w / 2, mod, w, color="#2a5", label="model: mean predicted P(k)")
ax.set_xticks(STARS); ax.set_xlabel("stars"); ax.set_ylabel("share of held-out ratings")
ax.set_title("Star distribution", fontsize=10); ax.legend(frameon=False, fontsize=8)
bins = pd.qcut(pred_liked[MAIN], 5, duplicates="drop")
cal = pd.DataFrame({"p": pred_liked[MAIN], "y": liked}).groupby(bins, observed=True).mean()
cb = pd.DataFrame({"p": p_person, "y": liked}).groupby(pd.qcut(p_person, 5, duplicates="drop"), observed=True).mean()
ax2.plot([0.3, 1], [0.3, 1], ":", color="#999")
ax2.plot(cb.p, cb.y, "s--", color="#bbb", label="person's own share liked")
ax2.plot(cal.p, cal.y, "o-", color="#2a5", label="ordered logit P(4)+P(5)")
ax2.set_xlabel("predicted P(liked), 5 equal groups"); ax2.set_ylabel("actual share liked (4-5)")
ax2.set_title("Calibration of P(liked)", fontsize=10); ax2.legend(frameon=False, fontsize=8)
fig.suptitle("Held-out 30%: predicted vs actual"); fig.tight_layout(); fig.savefig(HERE / "pred_vs_actual.png", dpi=150); plt.close(fig)

# chart 2: one perfume, two people: the skewed curve moves with generosity
typical = te.loc[(te.fra_rating - te.fra_rating.median()).abs().idxmin()]
pa = te.drop_duplicates("user_id").set_index("user_id").person_avg
lo_u, hi_u = pa.idxmin(), (pa - pa.quantile(0.75)).abs().idxmin()
fig, ax = plt.subplots(figsize=(5.4, 3.3))
for uid, col, lab in ((lo_u, "#c74", "tough rater"), (hi_u, "#2a5", "generous rater")):
    row = typical.copy(); row["person_avg"] = pa[uid]; row["match_total"] = 0.0
    p = np.asarray(res.model.predict(res.params, exog=row[SPECS[MAIN]].to_numpy(float)[None, :]))[0]
    ax.plot(STARS, p, "o-", color=col, label=f"{lab}: avg {pa[uid]:.2f}, P(liked) {p[3] + p[4]:.0%}")
ax.set_xticks(STARS); ax.set_xlabel("stars"); ax.set_ylabel("predicted probability")
ax.set_title(f"Same perfume ({typical.perfume}), two people", fontsize=10)
ax.legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(HERE / "example_person.png", dpi=150); plt.close(fig)
print("\ncharts: pred_vs_actual.png (distribution), example_person.png (skewed curve per person), elbow.png")


print("\n=== 5. Decision: for a new person, show the 3 catalogue perfumes with the highest P(liked) ===")
def predict_person(past, cands):
    """past: list of (perfume row, stars) a new person has rated. cands: perfume rows to score.
    Builds the same features as training (person_features: past = training ratings, candidates =
    unrated) and returns P(1..5), expected stars, P(liked) and the scent match for each candidate."""
    rows = [dict(p.to_dict(), user_id="NEW", split="train", rating=s) for p, s in past]
    rows += [dict(c.to_dict(), user_id="NEW", split="test", rating=0) for _, c in cands.iterrows()]
    f = person_features(pd.DataFrame(rows), top).iloc[len(past):]
    P = np.asarray(res.model.predict(res.params, exog=f[SPECS[MAIN]].to_numpy(float)))
    return pd.DataFrame({"perfume": cands.perfume.values, "accords": cands.accords.values,
                         "fra_rating": cands.fra_rating.values, "match": f.match_total.values.round(2),
                         "E[stars]": (P @ STARS).round(2), "P(liked)": (P[:, 3] + P[:, 4]).round(3),
                         "P(1..5)": [np.round(p, 2) for p in P]})
cat = df.drop_duplicates("perfume")
def pick(a, i): return cat[cat[f"acc_{a}"] == 1].iloc[i]
past = [(pick("citrus", 0), 5), (pick("aromatic", 1), 5), (pick("fresh spicy", 2), 4),
        (pick("vanilla", 0), 2), (pick("powdery", 3), 3), (pick("sweet", 4), 2)]
print("new input: a made-up person who rated 6 perfumes:")
for p_, s_ in past:
    print(f"    {s_} stars  {p_.perfume} ({p_.accords})")
seen = {p_.perfume for p_, _ in past}
out5 = predict_person(past, cat[~cat.perfume.isin(seen)]).sort_values("P(liked)", ascending=False)
print("show these 3 (highest P(liked)):")
print(out5.head(3).to_string(index=False))
print("for contrast, the 3 lowest:")
print(out5.tail(3).to_string(index=False))
print(f"P(liked) across the catalogue for this person: {out5['P(liked)'].min():.2f} to {out5['P(liked)'].max():.2f}")


print("\n=== 6. Value per month, baseline vs model ===")
print("Each test person's held-out perfumes are ranked; is the top one liked (4-5 stars)?")
bv, n = top_pick_liked(te, "score_base")
mv, _ = top_pick_liked(te, "score_B")
print(f"top pick liked: no-model product (show the best-rated perfume) {bv:.3f}, ordered logit {mv:.3f} ({n} people)")
print_assumptions()
print(value_table({"Baseline (best-rated)": bv, "Ordered logit": mv}).to_string())


print("\n=== 7. Sanity check: shuffle the training stars and refit ===")
shuf = fit(SPECS[MAIN], np.random.default_rng(1).permutation(tr.rating.to_numpy()))
Ps = np.asarray(shuf.model.predict(shuf.params, exog=te[SPECS[MAIN]].to_numpy(float)))
es = Ps @ STARS - y; pls = Ps[:, 3] + Ps[:, 4]
print(f"shuffled-outcome model: RMSE {np.sqrt(np.mean(es ** 2)):.3f}, MAE {np.mean(np.abs(es)):.3f}, "
      f"log-loss {log_loss(liked, pls):.3f}, AUC {roc_auc_score(liked, pls):.3f}")
print(f"beta(scent match) after shuffling: {shuf.params[3]:.3f} (p = {shuf.pvalues[3]:.3f})")
print("(should be no better than the overall-average baseline, AUC near 0.5)")
