"""Build quiz takers from REAL Amazon reviewers: infer each person's 9 quiz answers from their reviews.

The people, products and star ratings are real (perfumes: amazon_clean.csv, candles:
amazon_candles.csv). Only the quiz answers are made: we read half of each person's reviews and
fill in the 9-smell quiz the way they probably would have, then the models predict the OTHER half
of their ratings. A rating is never used to build the quiz answers that predict it.

How an answer is inferred (per person, per quiz smell, from the quiz half only):
  1. Evidence from ratings: every reviewed product that carries the smell's scent family
     (e.g. "Vanilla candle" -> vanilla, sweet) adds (its stars - the person's average stars).
  2. Evidence from text: every review that names the smell (e.g. "vanilla") adds the same
     (stars - average) once more. A 5-star review that says "love the vanilla" pushes vanilla up;
     a 2-star "too much vanilla" pushes it down.
  3. taste = sum of evidence / (number of pieces + 2)   (shrunk to 0 when there is little evidence)
  4. answer = 3.5 + taste (in standard units) + answer style + noise, rounded to 1-6.
     Answer style mixes the person's real generosity (0.3) with chance; noise is self-report error.
     These two knobs are MADE UP and the same as in build_synthetic.py.

    python data/build_review_quiz.py        # needs amazon_candles.csv + data/raw/amazon_candle_reviews.jsonl (build_candles.py)
"""
import json, re
from pathlib import Path
import numpy as np, pandas as pd

DATA = Path(__file__).resolve().parent
RAW = DATA / "raw"
SEED = 0
QUIZ_SHARE = 0.5        # share of each person's ratings read to fill in the quiz (rest = outcomes)
TEST_PEOPLE = 0.3       # share of PEOPLE held out, as in the synthetic data
SHRINK = 2              # pseudo-pieces of zero evidence
QUIZ_SIGNAL, QUIZ_STYLE, QUIZ_NOISE, STYLE_GEN_CORR = 1.0, 0.6, 0.8, 0.3   # MADE UP, as build_synthetic.py

# quiz smell: (perfume accords, candle tags, words in review text)
QUIZ = {
    "Fresh roses":                   (["rose", "floral"], ["floral"], r"\broses?\b|\bfloral"),
    "Christmas tree (Evergreen)":    (["woody", "aromatic"], ["woody"], r"\bpine\b|\bfir\b|evergreen|christmas tree|\bcedar|balsam|\bwoody"),
    "Air outside after summer rain": (["fresh", "aquatic", "green"], ["fresh", "aquatic", "green"], r"\brain\b|ozon|aquatic|\bocean|\bmarine|fresh air|\bgreen\b"),
    "Freshly baked cinnamon rolls":  (["warm spicy", "sweet"], ["warm spicy", "sweet"], r"cinnamon|bak(?:ed|ery|ing)|pastr|gourmand|cookie"),
    "Vanilla candle":                (["vanilla", "sweet"], ["vanilla", "sweet"], r"vanill"),
    "Freshly sliced ginger":         (["fresh spicy"], ["warm spicy"], r"ginger|pepper|\bspicy"),
    "Fresh peaches":                 (["fruity"], ["fruity"], r"\bpeach|fruity|\bfruit"),
    "Clean laundry":                 (["musky", "powdery"], ["fresh", "powdery", "musky"], r"laundry|\bclean\b|\bsoap|linen|powder|\bmusk"),
    "Orange peel":                   (["citrus"], ["citrus"], r"\borange|citrus|lemon|bergamot|grapefruit|mandarin"),
}


def fetch_perfume_text():
    """Review text for the (person, perfume) pairs in amazon_clean.csv (streams ~3.3 GB once)."""
    path = RAW / "amazon_perfume_review_text.jsonl"
    if path.exists():
        return path
    from build_amazon import stream
    df = pd.read_csv(DATA / "amazon_clean.csv")
    pairs = set(zip(df.user_id, df.parent_asin))
    with open(path, "w") as out:
        for cat in ("All_Beauty", "Beauty_and_Personal_Care"):
            for d in stream(f"review_categories/{cat}.jsonl.gz"):
                if (d["user_id"], d["parent_asin"]) in pairs:
                    out.write(json.dumps({k: d[k] for k in ("user_id", "parent_asin", "rating", "title", "text")}) + "\n")
    return path


def load_text(path):
    t = pd.read_json(path, lines=True).drop_duplicates(["user_id", "parent_asin"])
    t["text"] = (t.title.fillna("") + " " + t.text.fillna("")).str.lower()
    return t[["user_id", "parent_asin", "text"]]


def people_data():
    perf = pd.read_csv(DATA / "amazon_clean.csv").merge(load_text(fetch_perfume_text()),
                                                        on=["user_id", "parent_asin"], how="left")
    perf["source"], perf["family"] = "perfume", perf.accords.fillna("")
    cand = pd.read_csv(DATA / "amazon_candles.csv")
    cand = cand[cand.n_ratings >= 4].merge(load_text(RAW / "amazon_candle_reviews.jsonl"), on=["user_id", "parent_asin"], how="left")
    cand = cand.assign(source="candle", family=cand.tags, brand="candle", perfume=cand["product"].str[:60],
                       gender="", fra_rating=np.nan, fra_count=np.nan, accords=cand.tags)
    cols = ["user_id", "parent_asin", "rating", "brand", "perfume", "gender", "fra_rating", "fra_count", "accords",
            "source", "family", "text"]
    df = pd.concat([perf[cols], cand[cols]], ignore_index=True)
    df["user_id"] = df.source.str[0].str.upper() + "_" + df.user_id   # a person can appear in both: keep separate
    df["text"] = df.text.fillna("")
    return df


def main():
    rng = np.random.default_rng(SEED)
    df = people_data()
    # each person's ratings: half to read for the quiz, half to predict
    df["role"] = "outcome"
    for _, g in df.groupby("user_id"):
        df.loc[rng.permutation(g.index)[:int(np.ceil(QUIZ_SHARE * len(g)))], "role"] = "quiz"
    q = df[df.role == "quiz"].copy()
    q["dev"] = q.rating - q.groupby("user_id").rating.transform("mean")
    fam = q.family.str.split(";").map(set)

    taste, pieces = {}, {}
    for item, (accs, tags, words) in QUIZ.items():
        has_fam = [bool(f & (set(accs) if s == "perfume" else set(tags))) for f, s in zip(fam, q.source)]
        named = q.text.str.contains(words).to_numpy()
        ev = q.dev * (np.array(has_fam, int) + named)
        n = pd.Series(np.array(has_fam, int) + named, index=q.index).groupby(q.user_id).sum()
        taste[item] = ev.groupby(q.user_id).sum() / (n + SHRINK)
        pieces[item] = n
    taste, pieces = pd.DataFrame(taste), pd.DataFrame(pieces)
    z = (taste - taste.mean()) / taste.std()

    people = taste.index
    gen = df[df.role == "quiz"].groupby("user_id").rating.mean().reindex(people)
    gen_z = (gen - gen.mean()) / gen.std()
    style = STYLE_GEN_CORR * gen_z + np.sqrt(1 - STYLE_GEN_CORR ** 2) * rng.normal(size=len(people))
    ans = 3.5 + QUIZ_SIGNAL * z + QUIZ_STYLE * style.to_numpy()[:, None] + rng.normal(0, QUIZ_NOISE, z.shape)
    quiz = ans.round().clip(1, 6).astype(int)
    quiz.insert(0, "user_id", people)
    quiz.to_csv(DATA / "reviewquiz_quiz.csv", index=False)

    test_people = set(rng.choice(people, size=round(TEST_PEOPLE * len(people)), replace=False))
    out = df[df.role == "outcome"].copy()
    out["split"] = np.where(out.user_id.isin(test_people), "test", "train")
    cols = ["user_id", "parent_asin", "split", "rating", "brand", "perfume", "gender", "fra_rating", "fra_count",
            "accords", "source"]
    out[cols].to_csv(DATA / "reviewquiz_ratings.csv", index=False)
    pd.DataFrame({"user_id": people, **{f"evidence_{k}": pieces[k].values for k in QUIZ}}).to_csv(
        DATA / "reviewquiz_evidence.csv", index=False)

    lines = ["REAL people and stars; quiz answers INFERRED from half of each person's reviews (MADE UP style + noise)"]
    for s in ("perfume", "candle"):
        o = out[out.source == s]
        lines.append(f"{s}: {o.user_id.nunique()} people; {(df[(df.source == s) & (df.role == 'quiz')]).shape[0]} reviews read "
                     f"for the quiz; {len(o)} ratings to predict")
    lines.append(f"people split: {len(people) - len(test_people)} train / {len(test_people)} test (seed {SEED})")
    has = (pieces > 0).mean()
    lines.append("share of people with any evidence for each smell (else the answer is style + noise only):")
    lines += [f"  {k:<32} {v:.0%}   (named in text by {(q.text.str.contains(QUIZ[k][2]).groupby(q.user_id).any()).mean():.0%})"
              for k, v in has.items()]
    lines.append("average inferred answer: " + ", ".join(f"{k.split()[-1]} {v:.1f}" for k, v in quiz.iloc[:, 1:].mean().items()))
    lines.append("answer spread (sd across people): %.2f; same knobs as synthetic: signal %.1f, style %.1f, noise %.1f, style-generosity %.1f"
                 % (quiz.iloc[:, 1:].stack().std(), QUIZ_SIGNAL, QUIZ_STYLE, QUIZ_NOISE, STYLE_GEN_CORR))
    text = "\n".join(lines)
    print(text)
    (DATA / "reviewquiz_build_output.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
