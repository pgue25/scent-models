"""SYNTHETIC people for demo and development: quiz answers + 1-5 ratings of real perfumes.

The people are fake. The perfumes are the 1,725 real Fragrantica-matched perfumes in
amazon_clean.csv, and several knobs are calibrated on the real Amazon ratings (marked
CALIBRATED below). The rest are MADE UP and printed as such. Course validation must still use
real held-out data; see synthetic/README.md.

How a rating is made (ideal-point utility, NOT the form of any model in this repo):
  1. Each perfume gets a position in a 3-D scent space: the first 3 principal components of the
     real perfumes' 20 top-accord flags (CALIBRATED: PC1 woody/aromatic vs sweet/fruity,
     PC2 sweet/vanilla vs fresh/floral, PC3 powdery/musky vs citrus).
  2. Each person belongs to one of 4 personas. A persona's centre is the average position of the
     real perfumes that carry its anchor accords; a person's ideal point is that centre plus
     personal spread (MADE UP).
  3. latent = leniency (person) + quality x Fragrantica rating (perfume)
              + taste x closeness(ideal point, perfume), closeness = exp(-distance^2 / 2 tau^2)
              + hidden x (person's liking of a trait the accords do not describe) x (perfume's trait)
              + noise
  4. Stars = cut the latent at thresholds chosen so the share of 1-5 stars equals the real data.
  5. Quiz: 9 everyday smells (1-6). Each answer is a noisy read of how close the person's ideal
     point is to the smell's accords, plus a personal answer style (some people say 6 to everything).

Who rates what: each person rates as many perfumes as a real reviewer does (resampled from the
real counts), chosen in proportion to real Amazon popularity, tilted toward their taste
(buyers mostly pick perfumes they expect to like).

Writes:
  data/synthetic_ratings.csv        one row per (person, perfume), same columns as amazon_clean.csv
  data/synthetic_quiz.csv           one row per person: the 9 quiz answers
  data/synthetic_truth_people.csv   ANSWER KEY: persona, ideal point, leniency, answer style
  data/synthetic_truth_ratings.csv  ANSWER KEY: noise-free utility of each rated perfume
Models must never read the two truth files (synthetic/check.py tests this).

Run from the repo root:  python data/build_synthetic.py [--people 1000] [--taste 1.0] [--seed 0]
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent

# --------------------------------------------------------------- MADE-UP knobs (printed)
PERSONAS = {  # name: (anchor accords, share of people)
    "fresh & citrus":   (["citrus", "green", "aquatic", "fresh"], 0.30),
    "sweet gourmand":   (["vanilla", "caramel", "sweet"], 0.25),
    "floral & powdery": (["white floral", "floral", "rose", "powdery", "musky"], 0.25),
    "woody & spicy":    (["woody", "aromatic", "fresh spicy", "warm spicy", "lavender"], 0.20),
}
QUIZ = {  # everyday smell (same 9 as the v1 quiz): accords it stands for
    "Fresh roses": ["rose", "floral"],
    "Christmas tree (Evergreen)": ["woody", "aromatic"],
    "Air outside after summer rain": ["fresh", "aquatic", "green"],
    "Freshly baked cinnamon rolls": ["warm spicy", "sweet"],
    "Vanilla candle": ["vanilla", "sweet"],
    "Freshly sliced ginger": ["fresh spicy"],
    "Fresh peaches": ["fruity"],
    "Clean laundry": ["musky", "powdery"],
    "Orange peel": ["citrus"],
}
PERSON_SPREAD = 0.20   # sd of a person's ideal point around the persona centre (scent-space units)
HIDDEN = 0.5           # weight of the hidden trait (sd units of the latent)
CHOICE_TILT = 0.5      # how strongly people pick perfumes near their taste
QUIZ_SIGNAL, QUIZ_STYLE, QUIZ_NOISE = 1.0, 0.6, 0.8   # answer = 3.5 + signal*z + style + noise
STYLE_LENIENCY_CORR = 0.3                             # people generous in the quiz are generous in stars
TEST_SHARE = 0.3       # share of PEOPLE held out (the app's new users have no ratings)


def scent_space(products, top):
    """3-D positions of real perfumes from PCA of their accord flags, plus accord positions
    (the average position of perfumes carrying the accord)."""
    A = products[[f"acc_{a}" for a in top]].to_numpy(float)
    Ac = A - A.mean(0)
    _, _, Vt = np.linalg.svd(Ac, full_matrices=False)
    pos = Ac @ Vt[:3].T
    acc_pos = {a: pos[A[:, j] == 1].mean(0) for j, a in enumerate(top)}
    return pos, acc_pos


def closeness(ideal, pos, tau):
    d2 = ((ideal[:, None, :] - pos[None, :, :]) ** 2).sum(-1)
    return np.exp(-d2 / (2 * tau ** 2))


def simulate(real, products, pos, acc_pos, n_people, taste, leniency_sd, quality, rng):
    """One draw of people, choices and latent scores (before cutting into stars)."""
    names = list(PERSONAS)
    persona = rng.choice(len(names), n_people, p=[PERSONAS[n][1] for n in names])
    centres = np.array([np.mean([acc_pos[a] for a in PERSONAS[n][0]], axis=0) for n in names])
    ideal = centres[persona] + rng.normal(0, PERSON_SPREAD, (n_people, 3))
    tau = pos.std(0).mean()
    close = closeness(ideal, pos, tau)                       # people x perfumes
    zc = (close - close.mean()) / close.std()
    lenc = rng.normal(0, 1, n_people)
    style = STYLE_LENIENCY_CORR * lenc + np.sqrt(1 - STYLE_LENIENCY_CORR ** 2) * rng.normal(0, 1, n_people)
    hidden_pref, hidden_trait = rng.normal(0, 1, n_people), rng.normal(0, 1, len(products))
    zq = ((products.fra_rating - products.fra_rating.mean()) / products.fra_rating.std()).to_numpy()

    # who rates what: real per-person counts, real per-perfume popularity, tilted toward taste
    counts = rng.choice(real.groupby("user_id").size().to_numpy(), n_people)
    pop = products.n_amazon.to_numpy(float)
    rows = []
    for p in range(n_people):
        w = pop * np.exp(CHOICE_TILT * zc[p]); w /= w.sum()
        for j in rng.choice(len(products), min(counts[p], len(products)), replace=False, p=w):
            rows.append((p, j))
    p_idx, j_idx = np.array(rows).T
    utility = quality * zq[j_idx] + taste * zc[p_idx, j_idx] + HIDDEN * hidden_pref[p_idx] * hidden_trait[j_idx]
    latent = leniency_sd * lenc[p_idx] + utility + rng.normal(0, 1, len(p_idx))
    return dict(persona=persona, ideal=ideal, lenc=lenc * leniency_sd, style=style, hidden_pref=hidden_pref,
                p_idx=p_idx, j_idx=j_idx, utility=utility, latent=latent, tau=tau)


def to_stars(latent, shares):
    """Cut points so the share of each star equals the real share."""
    cuts = np.quantile(latent, np.cumsum(shares)[:-1])
    return 1 + np.searchsorted(cuts, latent), cuts


def stats(sim, stars, products):
    """The two numbers we calibrate on: spread of person averages, corr(stars, Fragrantica rating)."""
    d = pd.DataFrame({"p": sim["p_idx"], "r": stars, "fra": products.fra_rating.to_numpy()[sim["j_idx"]]})
    return d.groupby("p").r.mean().std(), d.r.corr(d.fra)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--people", type=int, default=1000)
    ap.add_argument("--taste", type=float, default=1.0, help="MADE UP weight of scent taste (sd units)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import sys; sys.path.insert(0, str(DATA.parent))
    from shared.data import load_amazon
    real, top = load_amazon()
    products = real.drop_duplicates("parent_asin").reset_index(drop=True)
    products["n_amazon"] = products.parent_asin.map(real.parent_asin.value_counts())
    shares = real.rating.value_counts(normalize=True).sort_index().to_numpy()
    target_sd, target_corr = real[real.split == "train"].groupby("user_id").rating.mean().std(), real.rating.corr(real.fra_rating)
    pos, acc_pos = scent_space(products, top)

    # CALIBRATED: leniency spread and Fragrantica-quality weight, by grid search on the real targets
    best = None
    for len_sd in np.arange(0.4, 2.01, 0.1):
        for q in [0.0, 0.05, 0.1, 0.15, 0.2, 0.3]:
            sim = simulate(real, products, pos, acc_pos, 400, args.taste, len_sd, q, np.random.default_rng(99))
            sd, corr = stats(sim, to_stars(sim["latent"], shares)[0], products)
            loss = ((sd - target_sd) / target_sd) ** 2 + ((corr - target_corr) / 0.05) ** 2
            if best is None or loss < best[0]:
                best = (loss, len_sd, q)
    _, len_sd, q = best

    rng = np.random.default_rng(args.seed)
    sim = simulate(real, products, pos, acc_pos, args.people, args.taste, len_sd, q, rng)
    stars, cuts = to_stars(sim["latent"], shares)
    uid = np.array([f"SYN{p:05d}" for p in range(args.people)])
    test_people = rng.random(args.people) < TEST_SHARE

    cols = ["parent_asin", "brand", "perfume", "gender", "fra_rating", "fra_count", "accords"]
    ratings = products.loc[sim["j_idx"], cols].reset_index(drop=True)
    ratings.insert(0, "user_id", uid[sim["p_idx"]])
    ratings.insert(2, "split", np.where(test_people[sim["p_idx"]], "test", "train"))
    ratings.insert(3, "rating", stars)
    ratings.to_csv(DATA / "synthetic_ratings.csv", index=False)

    # quiz answers
    names = list(PERSONAS)
    item_pos = np.array([np.mean([acc_pos[a] for a in acc], axis=0) for acc in QUIZ.values()])
    aff = closeness(sim["ideal"], item_pos, sim["tau"])
    z = (aff - aff.mean(0)) / aff.std(0)
    ans = 3.5 + QUIZ_SIGNAL * z + QUIZ_STYLE * sim["style"][:, None] + rng.normal(0, QUIZ_NOISE, z.shape)
    quiz = pd.DataFrame(np.clip(np.rint(ans), 1, 6).astype(int), columns=list(QUIZ))
    quiz.insert(0, "user_id", uid)
    quiz.to_csv(DATA / "synthetic_quiz.csv", index=False)

    truth = pd.DataFrame({"user_id": uid, "persona": [names[i] for i in sim["persona"]],
                          "ideal_1": sim["ideal"][:, 0], "ideal_2": sim["ideal"][:, 1], "ideal_3": sim["ideal"][:, 2],
                          "leniency": sim["lenc"], "answer_style": sim["style"], "hidden_pref": sim["hidden_pref"]})
    truth.round(4).to_csv(DATA / "synthetic_truth_people.csv", index=False)
    pd.DataFrame({"user_id": ratings.user_id, "parent_asin": ratings.parent_asin,
                  "true_utility": sim["utility"].round(4)}).to_csv(DATA / "synthetic_truth_ratings.csv", index=False)

    sd, corr = stats(sim, stars, products)
    comp = {"leniency (person)": len_sd ** 2, "quality (Fragrantica rating)": q ** 2,
            "scent taste": args.taste ** 2, "hidden trait": HIDDEN ** 2, "noise": 1.0}
    tot = sum(comp.values())
    print("SYNTHETIC data written: data/synthetic_ratings.csv, synthetic_quiz.csv, synthetic_truth_*.csv")
    print(f"{args.people} people ({test_people.sum()} test), {len(ratings):,} ratings of {ratings.parent_asin.nunique():,} real perfumes, seed {args.seed}")
    print("\nCALIBRATED on real Amazon ratings:")
    print(f"  star shares 1-5 (real = synthetic by construction): {np.round(shares, 3).tolist()}")
    print(f"  ratings per person and perfume popularity: resampled from the real data")
    print(f"  leniency sd {len_sd:.1f} -> sd of person averages {sd:.2f} (real {target_sd:.2f})")
    print(f"  quality weight {q:.2f} -> corr(stars, Fragrantica rating) {corr:.3f} (real {target_corr:.3f})")
    print(f"  scent space: PCA of real accords; persona centres from real perfumes with the anchor accords")
    print("\nMADE UP:")
    print(f"  taste weight {args.taste}, hidden-trait weight {HIDDEN}, person spread {PERSON_SPREAD}, choice tilt {CHOICE_TILT}")
    print(f"  personas and shares: " + ", ".join(f"{n} {PERSONAS[n][1]:.0%}" for n in names))
    print(f"  quiz: answer = 3.5 + {QUIZ_SIGNAL} x closeness + {QUIZ_STYLE} x style + noise sd {QUIZ_NOISE}, rounded to 1-6")
    print("\nShare of the latent score's variance from each part (before cutting into stars):")
    for k, v in comp.items():
        print(f"  {k:30s} {v / tot:.0%}")


if __name__ == "__main__":
    main()
