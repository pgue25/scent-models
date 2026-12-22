"""SYNTHETIC survey takers: fake people who fill out the "Find Your Scent" Google Form and rate
real perfumes and candles. For demo and development only, never for validation.

The form (Section 1: gender, age range, employment, how often you wear scent; Section 2: three
grids, each ranking 4 options 1-4 with one rank per option). Each grid has one option per
scent family:

    family   scents grid     aromas grid            perfumes grid
    fresh    Clean linen     Air after rain         Bergamot, lemon...
    floral   Fresh flowers   Spring garden          Rose, peony, soft...
    woody    Leather         Cabin with wood fire   Cedar, sandalwood...
    sweet    Coconut         Bakery                 Vanilla, tonka bean...

(The first grid replaced an earlier Lemon / Rose / Cedarwood / Vanilla grid that repeated the
perfume grid.)

How a fake person is made (LEARNED = measured on the real Amazon data, MADE UP = a choice):
  taste      z_f for the 4 families, standard normal, shifted by gender. The gender shift is
             LEARNED: how much more of each family men's vs women's perfume buyers bought.
             Independence between families is MADE UP.
  survey     each grid ranks the 4 options by z_f + Gumbel noise (Plackett-Luce). Noise scale
             MADE UP (Amazon has no survey answers). Ranks are unique, as on the form.
  ratings    each person rates products drawn from the real catalog (perfumes from
             amazon_clean.csv, candles from amazon_candles.csv), weighted by how often Amazon
             reviewers rated them. Hidden liking =
                 generosity + product quality + family appeal . shares
                 + strength x (z . centered shares) + noise
             cut into 1-5 stars so each category's star shares match Amazon (LEARNED).
             Generosity sd, product quality sd, noise sd and family appeal are LEARNED per
             category (quality sd from pairs of people rating the same product). The product's
             family shares come from its accords / title tags through FAMILY_OF (hand-made map).
  strength   how much taste moves stars. Three versions are written:
               none        lowest strength consistent with Amazon (0: taste does not move stars)
               amazon_max  highest strength consistent with Amazon. Consistent = simulated
                           Amazon-like reviewers (same rating counts, catalog and noise) show a
                           split-half taste agreement inside the real 95% interval. LEARNED
               strong      MADE UP, above what Amazon supports
  about-you  age, employment, wear frequency: shares MADE UP, no effect on taste or stars.

Outputs (per strength level L):
  data/synthetic_L_survey.csv    one row per person: about-you answers + 12 ranks (1 = favourite)
  data/synthetic_L_ratings.csv   one row per (person, product): category, family shares, stars,
                                 split (30% of PEOPLE are test)
  data/synthetic_L_truth.csv     ANSWER KEY (taste z_f, generosity); models must not read it
  data/synthetic_build_output.txt  this script's printout
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent
SEED = 0
N_PEOPLE = 1000
PER_CATEGORY = 10                 # MADE UP: products each person rates in each category
SURVEY_NOISE = 0.6                # MADE UP: Gumbel scale on the ranking grids (taste sd = 1)
STRONG = 1.5   # MADE UP: taste strength beyond anything the Amazon data supports
TEST_SHARE = 0.3
FAMILIES = ["fresh", "floral", "woody", "sweet"]

# Hand-made: Fragrantica accord / candle tag -> survey family. Unlisted words (musky, ...) are ignored.
FAMILY_OF = {
    "fresh": "citrus fresh aquatic marine ozonic green aromatic lavender herbal salty anis camphor mineral".split()
             + ["fresh spicy"],
    "floral": "floral rose tuberose violet iris powdery aldehydic".split() + ["white floral", "yellow floral"],
    "woody": "woody oud leather earthy smoky patchouli mossy tobacco conifer balsamic sand".split() + ["warm spicy"],
    "sweet": "sweet vanilla caramel coconut almond chocolate cacao honey coffee nutty lactonic cherry tropical "
             "fruity amber cinnamon whiskey rum beeswax".split() + ["soft spicy"],
}
WORD_TO_FAMILY = {w: f for f, ws in FAMILY_OF.items() for w in ws}

GRIDS = {  # column prefix: option per family, in FAMILIES order
    "scent": ["clean_linen", "fresh_flowers", "leather", "coconut"],
    "aroma": ["air_after_rain", "spring_garden", "cabin_wood_fire", "bakery"],
    "perfume": ["bergamot_lemon", "rose_peony", "cedar_sandalwood", "vanilla_tonka"],
}
ABOUT_YOU = {  # MADE UP shares
    "age_range": {"Under 18": 0.03, "18-20": 0.35, "21-24": 0.37, "25-35": 0.15, "Over 35": 0.10},
    "employment": {"Student": 0.70, "Professional": 0.22, "Other": 0.08},
    "wear_frequency": {"Everyday": 0.45, "Special occasions": 0.45, "Never": 0.10},
}


def shares(tag_string):
    """Share of a product's mapped accords/tags that fall in each family."""
    words = [w for w in str(tag_string).split(";") if w in WORD_TO_FAMILY]
    out = np.zeros(len(FAMILIES))
    for w in words:
        out[FAMILIES.index(WORD_TO_FAMILY[w])] += 1
    return out / max(len(words), 1)


def load_real():
    """Real Amazon ratings, both categories, with family shares."""
    p = pd.read_csv(DATA / "amazon_clean.csv")
    p = p.assign(category="perfume", product=p.brand + " " + p.perfume, tags=p.accords)
    c = pd.read_csv(DATA / "amazon_candles.csv").assign(category="candle")
    df = pd.concat([p, c], ignore_index=True)[["user_id", "parent_asin", "category", "product", "tags", "rating", "gender"]]
    S = np.vstack(df.tags.map(shares))
    df[FAMILIES] = S
    return df[S.sum(1) > 0].reset_index(drop=True)


def split_half_corr(df, rng, reps=20):
    """Does a person's family taste in one random half of their ratings agree with the other half?
    Taste per family = slope of (stars - person's half average) on the product's centered share.
    Returns the average correlation over families and repetitions."""
    X = df[FAMILIES].to_numpy() - df[FAMILIES].to_numpy().mean(0)
    out = []
    for _ in range(reps):
        h = rng.random(len(df)) < 0.5
        T = []
        for half in (h, ~h):
            g = df[half]
            dev = g.rating - g.groupby("user_id").rating.transform("mean")
            x = X[half]
            num = pd.DataFrame(x * dev.to_numpy()[:, None]).groupby(g.user_id.to_numpy()).sum()
            den = pd.DataFrame(x ** 2).groupby(g.user_id.to_numpy()).sum().clip(lower=1e-6)
            T.append(num / den)
        a, b = T[0].align(T[1], join="inner", axis=0)
        out.append(np.nanmean([a[j].corr(b[j]) for j in range(len(FAMILIES))]))
    return float(np.mean(out))


def learn(real):
    """Per-category numbers measured on real Amazon reviewers."""
    out = {}
    for cat, d in real.groupby("category"):
        mean = d.groupby("user_id").rating.transform("mean")
        dev = d.rating - mean
        # family appeal: within-person star deviation explained by family shares (shares sum to 1)
        appeal = np.linalg.lstsq(d[FAMILIES].to_numpy(), dev.to_numpy(), rcond=None)[0]
        resid = dev - d[FAMILIES].to_numpy() @ appeal
        n = d.groupby("user_id").size()
        # product quality: two different people's star deviations on the same product share only
        # the product's own effect, so their average product estimates its variance
        dd = d.assign(dev=dev)[["parent_asin", "user_id", "dev"]]
        pairs = dd.merge(dd, on="parent_asin")
        pairs = pairs[pairs.user_id_x < pairs.user_id_y]
        quality_sd = np.sqrt(max((pairs.dev_x * pairs.dev_y).mean(), 0.0))
        # within-person noise variance (unbiased), then generosity = between-person variance minus its noise part
        noise_var = (resid ** 2).sum() / (len(d) - len(n))
        gen_var = max(d.groupby("user_id").rating.mean().var() - noise_var * (1 / n).mean(), 0.0)
        out[cat] = dict(
            star_shares=d.rating.value_counts(normalize=True).sort_index().to_numpy(),
            appeal=appeal - appeal.mean(), noise_sd=np.sqrt(noise_var), gen_sd=np.sqrt(gen_var),
            n_ratings=n.to_numpy(), quality_sd=quality_sd,
            catalog=d.groupby("parent_asin").agg(product=("product", "first"), tags=("tags", "first"),
                                                 weight=("rating", "size"),
                                                 **{f: (f, "first") for f in FAMILIES}).reset_index(),
        )
        cl = out[cat]["catalog"]
        cl["quality"] = np.random.default_rng(SEED + 1).normal(0, quality_sd, len(cl))
    return out


def gender_shift(real):
    """Taste shift (in sd of person-level family share) for men's vs women's perfume buyers."""
    p = real[real.category == "perfume"]
    lean = p.groupby("user_id").gender.agg(lambda s: (s == "for men").mean() - (s == "for women").mean())
    prof = p.groupby("user_id")[FAMILIES].mean()
    men, women = prof[lean > 0.33], prof[lean < -0.33]
    sd = prof.std()
    shift = ((men.mean() - women.mean()) / sd).to_numpy()
    shares_ = {"Female": (lean < -0.33).mean(), "Male": (lean > 0.33).mean(), "mixed": ((lean.abs() <= 0.33)).mean()}
    return shift, shares_


def to_stars(latent, star_shares):
    """Cut a latent score into 1-5 so the star shares match the real ones."""
    cuts = np.quantile(latent, np.cumsum(star_shares)[:-1])
    return 1 + np.searchsorted(cuts, latent, side="right")


def simulate_ratings(rng, people_z, people_gen_z, L, cat, strength, n_per_person):
    """Ratings for one category. n_per_person: array, products per person."""
    cat_L = L[cat]
    catalog = cat_L["catalog"]
    w = catalog.weight.to_numpy(float) / catalog.weight.sum()
    S = catalog[FAMILIES].to_numpy()
    Sc = S - S.mean(0)
    rows = []
    for i, n in enumerate(n_per_person):
        idx = rng.choice(len(catalog), size=min(n, len(catalog)), replace=False, p=w)
        rows.append(np.column_stack([np.full(len(idx), i), idx]))
    rows = np.vstack(rows)
    pi, ji = rows[:, 0], rows[:, 1]
    latent = (cat_L["gen_sd"] * people_gen_z[pi] + S[ji] @ cat_L["appeal"] + catalog.quality.to_numpy()[ji]
              + strength * np.einsum("ij,ij->i", people_z[pi], Sc[ji])
              + rng.normal(0, cat_L["noise_sd"], len(pi)))
    stars = to_stars(latent, cat_L["star_shares"])
    return pi, ji, stars, latent


def calibrate_strength(L, real, rng, pops=8):
    """Strength at which simulated Amazon-like reviewers (same counts, same catalog, same noise)
    show the real split-half taste agreement, pooled over both categories. Also returns the range
    of strengths whose simulated agreement falls inside the 95% bootstrap interval of the real one."""
    cats = list(L)
    def pooled(dfs, reps):
        return float(np.mean([split_half_corr(d, np.random.default_rng(SEED), reps) for d in dfs]))
    real_dfs = [real[real.category == c] for c in cats]
    t = pooled(real_dfs, 20)
    boot = []
    for b in range(100):
        bd = []
        for d in real_dfs:
            ids = d.user_id.unique()
            pick = rng.choice(ids, len(ids))
            bd.append(pd.concat([d[d.user_id == u].assign(user_id=f"{u}_{k}") for k, u in enumerate(pick)]))
        boot.append(pooled(bd, 2))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    grid = np.round(np.arange(0, 1.61, 0.1), 2)
    sims = {}
    for s in grid:
        vals = []
        for _ in range(pops):
            for cat in cats:
                n = L[cat]["n_ratings"]
                z, g = rng.normal(size=(len(n), len(FAMILIES))), rng.normal(size=len(n))
                pi, ji, stars, _ = simulate_ratings(rng, z, g, L, cat, s, n)
                d = pd.DataFrame(L[cat]["catalog"][FAMILIES].to_numpy()[ji], columns=FAMILIES)
                d["user_id"], d["rating"] = pi, stars
                vals.append(split_half_corr(d, np.random.default_rng(SEED), 4))
        sims[float(s)] = float(np.mean(vals))
    best = min(sims, key=lambda s: abs(sims[s] - t))
    ok = [s for s, v in sims.items() if lo <= v <= hi]
    return best, (t, lo, hi), sims, (min(ok), max(ok))


def survey_ranks(rng, z):
    """Rank 1 (favourite) .. 4 per grid, one rank per option, from taste + Gumbel noise."""
    out = {}
    for grid, options in GRIDS.items():
        score = z + rng.gumbel(0, SURVEY_NOISE, z.shape)
        ranks = (-score).argsort(1).argsort(1) + 1
        for j, opt in enumerate(options):
            out[f"{grid}_{opt}"] = ranks[:, j]
    return pd.DataFrame(out)


def build(level, strength, L, shift, gshares, log):
    rng = np.random.default_rng(SEED)
    n = N_PEOPLE
    ids = np.array([f"SYN{i:05d}" for i in range(n)])
    p_pnts = 0.05  # MADE UP
    pf = gshares["Female"] + gshares["mixed"] / 2
    gender = rng.choice(["Female", "Male", "Prefer not to say"], size=n,
                        p=[pf * (1 - p_pnts), (1 - pf) * (1 - p_pnts), p_pnts])
    sign = np.where(gender == "Male", 0.5, np.where(gender == "Female", -0.5, 0.0))
    z = rng.normal(size=(n, len(FAMILIES))) + sign[:, None] * shift
    gen_z = rng.normal(size=n)

    survey = pd.DataFrame({"user_id": ids, "gender": gender})
    for col, dist in ABOUT_YOU.items():
        survey[col] = rng.choice(list(dist), size=n, p=list(dist.values()))
    survey = pd.concat([survey, survey_ranks(rng, z)], axis=1)

    test_people = rng.random(n) < TEST_SHARE
    parts, explained = [], []
    for cat in ["perfume", "candle"]:
        pi, ji, stars, latent = simulate_ratings(rng, z, gen_z, L, cat, strength, np.full(n, PER_CATEGORY))
        Sc = L[cat]["catalog"][FAMILIES].to_numpy() - L[cat]["catalog"][FAMILIES].to_numpy().mean(0)
        taste_part = strength * np.einsum("ij,ij->i", z[pi], Sc[ji])
        explained.append(f"  {cat:7s} taste explains {taste_part.var() / latent.var():.0%} of the hidden liking behind the stars")
        cg = L[cat]["catalog"].iloc[ji].reset_index(drop=True)
        parts.append(pd.DataFrame({
            "user_id": ids[pi], "product_id": cg.parent_asin, "category": cat, "product": cg["product"],
            "tags": cg.tags, **{f: cg[f].round(3) for f in FAMILIES}, "rating": stars,
            "split": np.where(test_people[pi], "test", "train")}))
    ratings = pd.concat(parts, ignore_index=True)
    truth = pd.DataFrame({"user_id": ids, **{f"taste_{f}": z[:, j].round(4) for j, f in enumerate(FAMILIES)},
                          "generosity": gen_z.round(4), "strength": strength})

    survey.to_csv(DATA / f"synthetic_{level}_survey.csv", index=False)
    ratings.to_csv(DATA / f"synthetic_{level}_ratings.csv", index=False)
    truth.to_csv(DATA / f"synthetic_{level}_truth.csv", index=False)

    log(f"\n[{level}] strength {strength} -> {n} people ({test_people.sum()} test), {len(ratings)} ratings")
    for cat, d in ratings.groupby("category"):
        log(f"  {cat:7s} stars 1-5: " + " ".join(f"{x:.0%}" for x in d.rating.value_counts(normalize=True).sort_index()))
    for line in explained:
        log(line)
    # how well does each person's survey track their true taste? (diagnostic, uses the answer key)
    fav = np.argmin(survey[[f"perfume_{o}" for o in GRIDS["perfume"]]].to_numpy(), 1)
    log(f"  perfume-grid #1 = truly favourite family: {(fav == z.argmax(1)).mean():.0%} (chance 25%)")
    agree = np.mean([np.corrcoef(survey[f"scent_{GRIDS['scent'][j]}"], survey[f"perfume_{GRIDS['perfume'][j]}"])[0, 1]
                     for j in range(4)])
    log(f"  scent-grid vs perfume-grid rank correlation, same family: {agree:.2f}")


def main():
    lines = []
    def log(s=""):
        print(s); lines.append(s)
    log("SYNTHETIC data: fake survey takers. Demo and development only, NOT validation.")
    real = load_real()
    L = learn(real)
    shift, gshares = gender_shift(real)
    log(f"real Amazon ratings with a mapped family: {len(real)} ({real.user_id.nunique()} people)")
    log("\nLEARNED from Amazon, per category:")
    for cat, v in L.items():
        log(f"  {cat:7s} stars 1-5 " + " ".join(f"{x:.0%}" for x in v["star_shares"])
            + f" | generosity sd {v['gen_sd']:.2f} | product quality sd {v['quality_sd']:.2f}"
            + f" | noise sd {v['noise_sd']:.2f} | products {len(v['catalog'])}")
        log(f"          family appeal (stars, centred) " + ", ".join(f"{f} {a:+.2f}" for f, a in zip(FAMILIES, v["appeal"])))
    log(f"  gender: perfume buyers mostly women's {gshares['Female']:.0%}, men's {gshares['Male']:.0%}, mixed {gshares['mixed']:.0%}")
    log("  taste shift men vs women (sd): " + ", ".join(f"{f} {s:+.2f}" for f, s in zip(FAMILIES, shift)))

    s_amz, (t, lo, hi), sims, (s_lo, s_hi) = calibrate_strength(L, real, np.random.default_rng(SEED))
    log("\nTaste strength calibration (split-half taste agreement, both categories pooled):")
    log(f"  real: {t:+.3f} (95% bootstrap interval {lo:+.3f} to {hi:+.3f})")
    log("  simulated by strength: " + ", ".join(f"{s}: {v:+.3f}" for s, v in sims.items()))
    log(f"  strengths consistent with the real interval: {s_lo} to {s_hi}")
    log(f"  -> none = {s_lo}, amazon_max = {s_hi} (LEARNED; best single guess {s_amz}, too noisy to use); strong = {STRONG} (MADE UP)")
    log(f"\nMADE UP: survey noise {SURVEY_NOISE}, {PER_CATEGORY} products per category per person, "
        f"independent family tastes, about-you shares {ABOUT_YOU}")

    for level, s in [("none", s_lo), ("amazon_max", s_hi), ("strong", STRONG)]:
        build(level, s, L, shift, gshares, log)
    (DATA / "synthetic_build_output.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.exit(main())
