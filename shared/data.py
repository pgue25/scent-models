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


# ---------------------------------------------------------------- SYNTHETIC (quiz + ratings)
# The 9 everyday smells of the quiz (1-6 scale) and the short names models use for them.
QUIZ_ITEMS = {"Fresh roses": "roses", "Christmas tree (Evergreen)": "evergreen",
              "Air outside after summer rain": "rain", "Freshly baked cinnamon rolls": "cinnamon",
              "Vanilla candle": "vanilla", "Freshly sliced ginger": "ginger", "Fresh peaches": "peaches",
              "Clean laundry": "laundry", "Orange peel": "orange"}


def quiz_features(quiz):
    """Quiz answers -> features. quiz_<smell> is the raw 1-6 answer; qc_<smell> is the answer minus
    the person's own average answer (removes "says 6 to everything"); quiz_mean is that average."""
    q = quiz.rename(columns=QUIZ_ITEMS)
    items = list(QUIZ_ITEMS.values())
    out = pd.DataFrame(index=q.index)
    out["quiz_mean"] = q[items].mean(axis=1)
    for s in items:
        out[f"quiz_{s}"] = q[s]
        out[f"qc_{s}"] = q[s] - out.quiz_mean
    if "user_id" in q:
        out.insert(0, "user_id", q.user_id)
    return out


def load_synthetic(name="synthetic"):
    """SYNTHETIC people (data/build_synthetic.py): quiz answers + 1-5 ratings of real perfumes.
    One row per (person, perfume). `split` holds out 30% of PEOPLE: test people are new users,
    the model sees only their quiz answers. Never reads the answer-key (truth) files.
    name="reviewquiz": REAL Amazon people and stars with quiz answers inferred from their other
    reviews (data/build_review_quiz.py)."""
    df = pd.read_csv(DATA / f"{name}_ratings.csv")
    df["fra_rating"] = df.fra_rating.fillna(df.fra_rating.median())
    df["fra_log_count"] = np.log1p(df.fra_count.fillna(df.fra_count.median()))
    df["liked"] = (df.rating >= 4).astype(int)
    top = top_accords(df.drop_duplicates("parent_asin").accords)
    quiz = quiz_features(pd.read_csv(DATA / f"{name}_quiz.csv"))
    df = pd.concat([df, accord_matrix(df.accords, top)], axis=1).merge(quiz, on="user_id")
    return df, top, quiz


def add_quiz_matches(df, top):
    """qmatch_<smell>_<accord> = centered quiz answer x perfume has accord: lets a linear model learn
    which everyday smells go with which accords."""
    new = {f"qmatch_{s}_{a}": df[f"qc_{s}"] * df[f"acc_{a}"] for s in QUIZ_ITEMS.values() for a in top}
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)


def synthetic_feature_names(top):
    """Quiz-only inputs. A rating is predicted from the person's 9 answers and which scent family
    is being rated (answer x accord). No product facts: no popularity, no Fragrantica rating,
    no per-perfume or per-accord average, so everything the model knows comes from the quiz."""
    q = ["quiz_mean"] + [f"qc_{s}" for s in QUIZ_ITEMS.values()]
    m = [f"qmatch_{s}_{a}" for s in QUIZ_ITEMS.values() for a in top]
    return q + m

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
