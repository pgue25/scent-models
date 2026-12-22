"""Loading and feature building shared by every model. Models never touch raw files."""
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
N_ACCORDS = 20
SEED = 0


def accord_matrix(accords, top):
    """0/1 matrix: does each product list each of the `top` accords among its top 5."""
    sets = accords.fillna("").str.split(";").map(set)
    return pd.DataFrame({f"acc_{a}": sets.map(lambda s: int(a in s)) for a in top}, index=accords.index)


def top_accords(accords, n=N_ACCORDS):
    return accords.fillna("").str.split(";").explode().loc[lambda s: s != ""].value_counts().index[:n].tolist()


# ---------------------------------------------------------------- Amazon (people x products)
def load_amazon():
    """Real Amazon fragrance ratings (see data/README.md). One row per (person, product).
    `split` holds out 30% of each person's ratings as test."""
    df = pd.read_csv(DATA / "amazon_clean.csv")
    df["fra_rating"] = df.fra_rating.fillna(df.fra_rating.median())
    df["fra_log_count"] = np.log1p(df.fra_count.fillna(df.fra_count.median()))
    df["liked"] = (df.rating >= 4).astype(int)
    top = top_accords(df.drop_duplicates("parent_asin").accords)
    return pd.concat([df, accord_matrix(df.accords, top)], axis=1), top


def person_features(df, top):
    """Features describing each person, built from TRAINING ratings only.

    For a training row the row's own rating is left out (leave-one-out), so the model never
    sees the answer it is predicting. For a test row all of the person's training ratings are used.
      person_avg       average stars
      person_n         number of ratings used
      taste_<accord>   average of (stars - person_avg) over their products with that accord
      match_<accord>   taste_<accord> x the product has that accord
      match_total      sum of match_<accord>
    """
    acc = [f"acc_{a}" for a in top]
    tr = df[df.split == "train"]
    S = tr.groupby("user_id").rating.agg(["sum", "count"])
    # per person: sum of stars and count on products with each accord
    A = tr[acc].to_numpy(float)
    r = tr.rating.to_numpy(float)
    users = tr.user_id.to_numpy()
    sumA = pd.DataFrame(A * r[:, None], index=users, columns=acc).groupby(level=0).sum()
    cntA = pd.DataFrame(A, index=users, columns=acc).groupby(level=0).sum()

    out = df.copy()
    is_tr = (out.split == "train").to_numpy()
    own = np.where(is_tr, out.rating, 0.0)
    own_acc = out[acc].to_numpy(float) * is_tr[:, None]
    s = S.loc[out.user_id, "sum"].to_numpy() - own
    c = S.loc[out.user_id, "count"].to_numpy() - is_tr
    avg = s / c
    sa = sumA.loc[out.user_id].to_numpy() - own_acc * out.rating.to_numpy()[:, None]
    ca = cntA.loc[out.user_id].to_numpy() - own_acc
    taste = np.divide(sa - ca * avg[:, None], ca, out=np.zeros_like(sa), where=ca > 0)
    out["person_avg"], out["person_n"] = avg, c
    for j, a in enumerate(top):
        out[f"taste_{a}"] = taste[:, j]
        out[f"match_{a}"] = taste[:, j] * out[f"acc_{a}"]
    out["match_total"] = out[[f"match_{a}" for a in top]].sum(axis=1)
    return out


def amazon_feature_names(top):
    return (["person_avg", "person_n", "fra_rating", "fra_log_count"] + [f"acc_{a}" for a in top]
            + [f"taste_{a}" for a in top] + [f"match_{a}" for a in top] + ["match_total"])


# ---------------------------------------------------------------- Kaggle (products only)
def load_kaggle(min_ratings=50):
    """Fragrantica perfumes (product level only: no per-user data exists in this source).
    Keeps perfumes with at least `min_ratings` ratings so the average is meaningful.
    Random 70/30 split of perfumes."""
    df = pd.read_csv(DATA / "kaggle_products.csv")
    df = df[(df.rating_count >= min_ratings) & (df.accords.fillna("") != "")].reset_index(drop=True)
    top = top_accords(df.accords)
    df = pd.concat([df, accord_matrix(df.accords, top)], axis=1)
    for g in ("women", "men", "women and men"):
        df[f"gender_{g.replace(' ', '_')}"] = (df.gender == g).astype(int)
    df["log_count"] = np.log1p(df.rating_count)
    test = np.random.default_rng(SEED).random(len(df)) < 0.3
    df["split"] = np.where(test, "test", "train")
    return df, top


# ---------------------------------------------------------------- Amazon, generosity controlled
SHRINK = 3  # pseudo-ratings at the overall average added to each person's "normal"


def person_features_centered(df, top, shrink=SHRINK):
    """Like person_features, but every number is relative to the person's own "normal".

      normal         the person's average stars on their TRAINING ratings, pulled toward the
                     overall training average by `shrink` pseudo-ratings (leave-one-out for
                     training rows, so a row never helps set its own normal)
      target         stars - normal  (what the regression predicts)
      above_normal   1 if stars > normal (what the tree predicts)
      ctaste_<acc>   average of (stars - normal) over the person's OTHER training perfumes with
                     that accord; 0 if none
      cmatch_<acc>   ctaste_<acc> x the perfume has that accord; cmatch_total their sum
    Test ratings are never used to build any feature.
    """
    acc = [f"acc_{a}" for a in top]
    tr = df[df.split == "train"]
    mu = tr.rating.mean()
    S = tr.groupby("user_id").rating.agg(["sum", "count"])
    A = tr[acc].to_numpy(float); r = tr.rating.to_numpy(float); users = tr.user_id.to_numpy()
    sumA = pd.DataFrame(A * r[:, None], index=users, columns=acc).groupby(level=0).sum()
    cntA = pd.DataFrame(A, index=users, columns=acc).groupby(level=0).sum()

    out = df.copy()
    is_tr = (out.split == "train").to_numpy()
    rating = out.rating.to_numpy(float)
    s = S.loc[out.user_id, "sum"].to_numpy() - np.where(is_tr, rating, 0)
    c = S.loc[out.user_id, "count"].to_numpy() - is_tr
    normal = (s + shrink * mu) / (c + shrink)
    own = out[acc].to_numpy(float) * is_tr[:, None]
    sa = sumA.loc[out.user_id].to_numpy() - own * rating[:, None]
    ca = cntA.loc[out.user_id].to_numpy() - own
    taste = np.divide(sa - ca * normal[:, None], ca, out=np.zeros_like(sa), where=ca > 0)
    out["normal"], out["person_n"] = normal, c
    out["target"] = rating - normal
    out["above_normal"] = (out.target > 0).astype(int)
    for j, a in enumerate(top):
        out[f"ctaste_{a}"] = taste[:, j]
        out[f"cmatch_{a}"] = taste[:, j] * out[f"acc_{a}"]
    out["cmatch_total"] = out[[f"cmatch_{a}" for a in top]].sum(axis=1)
    return out


def centered_feature_names(top, scent=True):
    """Generosity is already removed from the target, so `normal` is not an input."""
    base = ["person_n", "fra_rating", "fra_log_count"]
    if not scent:
        return base
    return base + [f"acc_{a}" for a in top] + [f"ctaste_{a}" for a in top] + [f"cmatch_{a}" for a in top] + ["cmatch_total"]


# ---------------------------------------------------------------- Amazon, persona (cluster) taste
def person_taste_profiles(df, top, split="train"):
    """person x accord: average (stars - person's TRAINING average) over the person's perfumes
    with that accord in `split`, 0 if none. Used to cluster people into taste personas."""
    acc = [f"acc_{a}" for a in top]
    avg = df[df.split == "train"].groupby("user_id").rating.mean()
    r = df[df.split == split]
    dev = r.rating - r.user_id.map(avg)
    num = r[acc].mul(dev, axis=0).groupby(r.user_id).sum()
    cnt = r[acc].groupby(r.user_id).sum()
    return (num / cnt.replace(0, np.nan)).fillna(0.0).reindex(avg.index).fillna(0.0).rename(columns=lambda c: c[4:])


def cluster_match(df, top, profiles, km):
    """Persona version of the match score, with no row helping to pick its own persona.

    Each row is assigned to a persona by `km` (k-means fit on TRAINING profiles) from the
    person's taste_<accord> columns of person_features, which for a training row leave that
    row's rating out. The persona's taste for each accord is the average training profile of the
    persona's members, leaving the person themself out.
      persona          the row's persona
      pmatch_<accord>  persona taste x the perfume has that accord;  pmatch_total  their sum
    Remaining leak (small): the k-means centers were fit on full training profiles."""
    lab = pd.Series(km.labels_, index=profiles.index)
    sums = profiles.groupby(lab.values).sum()
    sizes = lab.value_counts()
    row_c = km.predict(df[[f"taste_{a}" for a in top]].to_numpy(float))
    own_p = profiles.loc[df.user_id].to_numpy(float)
    own_in = (lab.loc[df.user_id].to_numpy() == row_c)[:, None]
    n = sizes.loc[row_c].to_numpy()[:, None] - own_in
    ptaste = (sums.loc[row_c].to_numpy() - own_p * own_in) / np.maximum(n, 1)
    out = df.copy()
    out["persona"] = row_c
    for j, a in enumerate(top):
        out[f"pmatch_{a}"] = ptaste[:, j] * out[f"acc_{a}"]
    out["pmatch_total"] = out[[f"pmatch_{a}" for a in top]].sum(axis=1)
    return out


# ---------------------------------------------------------------- SYNTHETIC survey takers
# The "Find Your Scent" Google Form: three grids, each ranking one option per scent family 1-4.
FAMILIES = ["fresh", "floral", "woody", "sweet"]
GRIDS = {"scent": ["clean_linen", "fresh_flowers", "leather", "coconut"],
         "aroma": ["air_after_rain", "spring_garden", "cabin_wood_fire", "bakery"],
         "perfume": ["bergamot_lemon", "rose_peony", "cedar_sandalwood", "vanilla_tonka"]}
ABOUT_YOU = {"gender": ["Male", "Prefer not to say"], "age_range": ["Under 18", "18-20", "25-35", "Over 35"],
             "employment": ["Professional", "Other"], "wear_frequency": ["Special occasions", "Never"]}
SYNTHETIC_LEVELS = ["none", "amazon_max", "strong"]


def survey_features(survey):
    """Survey answers -> one row per person.
      q_<grid>_<option>  points for that answer: 3 for ranked 1st ... 0 for ranked 4th
      pref_<family>      average points for the family over the 3 grids, minus 1.5 (0 = middle)
      about-you dummies  (first answer of each question is the reference)"""
    out = pd.DataFrame({"user_id": survey.user_id})
    for g, opts in GRIDS.items():
        for o in opts:
            out[f"q_{g}_{o}"] = 4 - survey[f"{g}_{o}"]
    for j, f in enumerate(FAMILIES):
        out[f"pref_{f}"] = np.mean([out[f"q_{g}_{opts[j]}"] for g, opts in GRIDS.items()], axis=0) - 1.5
    for col, levels in ABOUT_YOU.items():
        for lv in levels:
            out[f"{col}={lv}"] = (survey[col] == lv).astype(int)
    return out


def load_synthetic_survey(level):
    """SYNTHETIC: fake people who filled out the form (data/build_synthetic.py) and rated real
    perfumes and candles. One row per (person, product). `split` holds out 30% of PEOPLE: test
    people are new users seen only through their survey. Never reads the answer-key files.
      share_<family>   the product's share of accords/tags in each family
      match_<family>   pref_<family> x share_<family>;  match_total  their sum
      male_x_<family>  gender=Male x share_<family> (lets a model personalise by gender alone)
      candle           1 for candles, 0 for perfumes
      liked            stars 4-5"""
    assert level in SYNTHETIC_LEVELS
    df = pd.read_csv(DATA / f"synthetic_{level}_ratings.csv")
    survey = pd.read_csv(DATA / f"synthetic_{level}_survey.csv")
    return add_survey_features(df, survey)


def add_survey_features(df, survey):
    """Ratings (one row per person and product, with family shares) + survey answers -> the
    model's columns (see load_synthetic_survey). Returns (df, survey, feats)."""
    df = df.rename(columns={f: f"share_{f}" for f in FAMILIES})
    feats = survey_features(survey)
    df = df.merge(feats, on="user_id")
    for f in FAMILIES:
        df[f"match_{f}"] = df[f"pref_{f}"] * df[f"share_{f}"]
    df["match_total"] = df[[f"match_{f}" for f in FAMILIES]].sum(axis=1)
    for f in FAMILIES:
        df[f"male_x_{f}"] = df["gender=Male"] * df[f"share_{f}"]
    df["candle"] = (df.category == "candle").astype(int)
    df["liked"] = (df.rating >= 4).astype(int)
    return df, survey, feats


def load_app_ratings(folder=DATA):
    """REAL app users (data/build_app_ratings.py): survey answers + the stars they gave products the
    app showed them. Same columns as load_synthetic_survey plus `created_at` (when they took the
    survey) and `smelled`. Returns (df, survey, feats), or None if the files do not exist yet."""
    folder = Path(folder)
    if not (folder / "app_survey.csv").exists():
        return None
    survey = pd.read_csv(folder / "app_survey.csv", parse_dates=["created_at"])
    df = pd.read_csv(folder / "app_ratings.csv")
    return add_survey_features(df.merge(survey[["user_id", "created_at"]], on="user_id"), survey.drop(columns="created_at"))


def survey_feature_names(feats, scent=True):
    """Inputs a new user can give: the survey, plus facts about the product being rated.
    scent=False keeps only the product facts and about-you answers (no ranking grids)."""
    about = [c for c in feats.columns if "=" in c]
    product = ["candle"] + [f"share_{f}" for f in FAMILIES]
    about += [f"male_x_{f}" for f in FAMILIES]
    if not scent:
        return product + about
    q = [c for c in feats.columns if c.startswith("q_") or c.startswith("pref_")]
    return product + about + q + [f"match_{f}" for f in FAMILIES] + ["match_total"]


def product_average(train, test):
    """Best-rated baseline: each product's average stars among TRAINING people, shrunk toward its
    category average by 3 pseudo-ratings (most products have few ratings)."""
    cat = train.groupby("category").rating.mean()
    g = train.groupby("product_id").agg(s=("rating", "sum"), n=("rating", "size"), c=("category", "first"))
    avg = (g.s + 3 * g.c.map(cat)) / (g.n + 3)
    return test.product_id.map(avg).fillna(test.category.map(cat)).to_numpy()


# Example new user for the decision step: a woman, 18-20, who ranks the fresh option first in
# every grid and the woody option last.
NEW_USER = {"user_id": "NEW", "gender": "Female", "age_range": "18-20", "employment": "Student",
            "wear_frequency": "Everyday",
            "scent_clean_linen": 1, "scent_fresh_flowers": 2, "scent_leather": 4, "scent_coconut": 3,
            "aroma_air_after_rain": 1, "aroma_spring_garden": 2, "aroma_cabin_wood_fire": 4, "aroma_bakery": 3,
            "perfume_bergamot_lemon": 1, "perfume_rose_peony": 3, "perfume_cedar_sandalwood": 4,
            "perfume_vanilla_tonka": 2}


def new_user_rows(df, answers=NEW_USER):
    """Every product in `df` (one row per product name and category) paired with one new user's
    survey answers, with the same columns load_synthetic_survey builds."""
    nf = survey_features(pd.DataFrame([answers])).iloc[0]
    cat = (df.drop_duplicates(["category", "product"])
           [["product_id", "category", "product", "tags", *[f"share_{f}" for f in FAMILIES]]].copy())
    for c in nf.index.drop("user_id"):
        cat[c] = nf[c]
    for f in FAMILIES:
        cat[f"match_{f}"] = cat[f"pref_{f}"] * cat[f"share_{f}"]
        cat[f"male_x_{f}"] = cat["gender=Male"] * cat[f"share_{f}"]
    cat["match_total"] = cat[[f"match_{f}" for f in FAMILIES]].sum(axis=1)
    cat["candle"] = (cat.category == "candle").astype(int)
    return cat
