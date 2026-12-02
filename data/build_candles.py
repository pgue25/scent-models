"""Build data/amazon_candles.csv: real people rating scented candles (Amazon Reviews 2023, Home_and_Kitchen).

Same smell / junk / flat-rater filters as build_amazon.py, so counts are comparable with the
perfume data. Candles have no Fragrantica match, so each candle's scent tags come from its
own title.

Steps (counts printed and copied into data/README.md):
  1. Candle products: Home_and_Kitchen metadata in the "Candles" category tree
     (not holders or accessories), minus birthday candles and flameless / LED candles.
  2. Their reviews, de-duplicated on (reviewer, product).
  3. Scent filter: talks about the smell; drop shipping / price / damage / fake talk.
  4. Reviewers with 3+ such reviews who did not give every candle the same stars.
  5. Candle has at least one scent tag from its text.
  6. Split each person's ratings 70/30 (seed 0). The file keeps everyone with 3+ ratings;
     filter on `n_ratings` for 7+.

    python data/build_candles.py     # streams ~11 GB once into small files in data/raw/
"""
import json, re, subprocess
from pathlib import Path
import numpy as np, pandas as pd

from build_amazon import BASE, SMELL, JUNK, TEST_SHARE, SEED

RAW = Path(__file__).parent / "raw"
OUT = Path(__file__).parent / "amazon_candles.csv"
NOT_SCENTED = r"\bflameless\b|\bled\b|battery|birthday|\bnumber\b|cake topper|unscented|\bfragrance[- ]free\b"

# Scent tags, named like Fragrantica accords so candles and perfumes share one vocabulary.
TAGS = {
    "citrus":     r"lemon|\blime\b|orange(?! blossom)|grapefruit|bergamot|citrus|tangerine|mandarin|yuzu|clementine",
    "aquatic":    r"\bocean|\bsea\b|sea ?salt|\bbeach|\brain\b|\bwater\b|aquatic|\bsurf\b|coastal|\bmarine",
    "fresh":      r"\blinen|\bcotton|\bclean\b|fresh air|laundry|\bbreeze",
    "green":      r"\bgrass|\bgreen\b|bamboo|cucumber|fig leaf|tomato leaf|\bleaf\b|\bleaves\b",
    "aromatic":   r"lavender|\bsage\b|rosemary|eucalyptus|\bmint\b|peppermint|spearmint|\bbasil|\bthyme|\bherb",
    "floral":     r"\brose\b|\broses\b|jasmine|gardenia|\blily|\bpeony|lilac|magnolia|honeysuckle|floral|flower|blossom|tuberose|freesia|hydrangea|wisteria|violet",
    "fruity":     r"\bapple|\bpear\b|berry|berries|cherry|\bpeach|mango|pineapple|\bplum\b|pomegranate|watermelon|\bmelon|passion ?fruit|\bfig\b|cranberr|\bgrape\b",
    "coconut":    r"coconut",
    "vanilla":    r"vanilla",
    "sweet":      r"caramel|sugar|cookie|\bcake\b|cupcake|frosting|maple|\bhoney|chocolate|cocoa|marshmallow|\bbutter|\bpie\b|praline|toffee|candy|cotton candy|\bbaked|bakery|cinnamon roll|snickerdoodle",
    "warm spicy": r"cinnamon|clove|nutmeg|pumpkin|\bchai\b|ginger|\bspice|\bspiced|cardamom",
    "woody":      r"\bwood|cedar|sandalwood|teakwood|mahogany|\bpine\b|\bfir\b|balsam|\boud\b|birch|cypress|christmas tree|evergreen|\bspruce",
    "smoky":      r"smoke|smoky|fireside|campfire|bonfire|leather|tobacco|fireplace",
    "earthy":     r"\bearth|\bmoss|patchouli|vetiver|\bsoil",
    "amber":      r"\bamber|incense|myrrh|frankincense|\bresin",
    "musky":      r"\bmusk",
    "powdery":    r"powder|baby",
    "coffee":     r"coffee|espresso|latte|mocha",
}


def stream(name):
    p = subprocess.Popen(f"curl -sL {BASE}/{name} | gunzip", shell=True, stdout=subprocess.PIPE, text=True)
    yield from p.stdout


def candle_products():
    path = RAW / "amazon_candle_meta.jsonl"
    if not path.exists():
        with open(path, "w") as out:
            for line in stream("meta_categories/meta_Home_and_Kitchen.jsonl.gz"):
                if "Candles" not in line:
                    continue
                d = json.loads(line)
                cats = " > ".join(d.get("categories") or [])
                if "Candles & Holders > Candles" in cats:
                    keep = {k: d.get(k) for k in ("parent_asin", "title", "store", "features")}
                    keep["categories"] = cats
                    out.write(json.dumps(keep) + "\n")
    m = pd.read_json(path, lines=True).drop_duplicates("parent_asin")
    return m


def candle_reviews(asins):
    path = RAW / "amazon_candle_reviews.jsonl"
    if not path.exists():
        pat = re.compile(r'"parent_asin": "([^"]+)"')
        with open(path, "w") as out:
            for line in stream("review_categories/Home_and_Kitchen.jsonl.gz"):
                a = pat.search(line)
                if a and a.group(1) in asins:
                    d = json.loads(line)
                    out.write(json.dumps({k: d[k] for k in ("user_id", "parent_asin", "rating", "title", "text")}) + "\n")
    return pd.read_json(path, lines=True).drop_duplicates(["user_id", "parent_asin"])


WAX_WORDS = r"woodwick|cotton wick|smokeless|coconut (?:soy|blend)|coconut (?:wax|oil)|wood(?:en)? wick(?:s|ed)?|crackling wick|soy wax|beeswax"


def tag(text):
    t = re.sub(WAX_WORDS, " ", text.lower())  # what the candle is made of, not how it smells
    return ";".join(k for k, rx in TAGS.items() if re.search(rx, t))


def main():
    RAW.mkdir(exist_ok=True)
    counts = []
    def log(step, df=None, people=None):
        counts.append((step, None if df is None else len(df), people))
        print(f"{step:<60} {'' if df is None else len(df):>10} {'' if people is None else people:>10}")

    meta = candle_products()
    log("products in the Candles category tree", meta)
    meta = meta[~meta.title.fillna("").str.lower().str.contains(NOT_SCENTED)]
    log("  minus birthday / flameless / LED / unscented", meta)
    meta["tags"] = meta.title.fillna("").map(tag)
    # Title only: a hand check found tags from the bullet points wrong 4 times out of 4
    # (they list every scent in a gift set, or generic words like "fresh").
    print(f"  title names a scent: {(meta.tags != '').sum()} of {len(meta)}")

    rev = candle_reviews(set(meta.parent_asin))
    log("candle reviews", rev, rev.user_id.nunique())
    t = (rev.title.fillna("") + " " + rev.text.fillna("")).str.lower()
    rev = rev[t.str.contains(SMELL)]
    log("talks about the smell", rev, rev.user_id.nunique())
    t = (rev.title.fillna("") + " " + rev.text.fillna("")).str.lower()
    rev = rev[~t.str.contains(JUNK)]
    log("no shipping / price / damage / fake words", rev, rev.user_id.nunique())
    rev = rev[rev.groupby("user_id").parent_asin.transform("nunique") >= 3]
    rev = rev[rev.groupby("user_id").rating.transform(lambda x: x.max() - x.min()) > 0]
    log("reviewers with 3+ such reviews, not all the same stars", rev, rev.user_id.nunique())
    n7 = rev.groupby("user_id").size()
    log("  of which reviewers with 7+", rev[rev.user_id.isin(n7[n7 >= 7].index)], int((n7 >= 7).sum()))

    rev = rev.merge(meta[["parent_asin", "title", "tags"]].rename(columns={"title": "product"}), on="parent_asin")
    rev = rev[rev.tags != ""]
    rev = rev[rev.groupby("user_id").parent_asin.transform("size") >= 3]
    rev = rev[rev.groupby("user_id").rating.transform(lambda x: x.max() - x.min()) > 0].reset_index(drop=True)
    log("candle has a scent tag; still 3+ reviews, not all same stars", rev, rev.user_id.nunique())
    n = rev.groupby("user_id").size()
    log("  of which reviewers with 7+", rev[rev.user_id.isin(n[n >= 7].index)], int((n >= 7).sum()))
    rev["n_ratings"] = rev.user_id.map(n)

    rng = np.random.default_rng(SEED)
    rev["split"] = "train"
    for _, g in rev.groupby("user_id"):
        rev.loc[rng.permutation(g.index)[:round(TEST_SHARE * len(g))], "split"] = "test"
    cols = ["user_id", "parent_asin", "split", "rating", "n_ratings", "product", "tags"]
    rev[cols].to_csv(OUT, index=False)
    pd.DataFrame(counts, columns=["step", "reviews", "reviewers"]).to_csv(RAW / "candle_counts.csv", index=False)
    print(f"wrote {OUT}: {len(rev)} ratings, {rev.user_id.nunique()} people, {rev.parent_asin.nunique()} candles")
    print("stars:", (rev.rating.value_counts(normalize=True).sort_index() * 100).round().to_dict())
    print("tags:", rev.tags.str.split(";").explode().value_counts().to_dict())


if __name__ == "__main__":
    main()
