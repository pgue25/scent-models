"""Pull the real survey answers and star ratings saved by the app (pipai-group-2, POST /api/ratings)
into data/app_survey.csv and data/app_ratings.csv, in the same format as the synthetic files.

Needs the app database's address: DATABASE_URL in the environment, or --env-file pointing at the
app repo's .env (never commit that file). Rows from visitor ids starting with TEST are skipped.
Both output files are git-ignored (answers from real people).
Run from the repo root:  python data/build_app_ratings.py --env-file ../pipai-group-2/.env
"""
import argparse, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "export"))
import pandas as pd
import psycopg
from shared.data import FAMILIES, GRIDS
from export_model import catalog

DATA = ROOT / "data"
ANSWERS = ["gender", "age_range", "employment", "wear_frequency"] + [f"{g}_{o}" for g, opts in GRIDS.items() for o in opts]


def database_url(env_file):
    if os.environ.get("DATABASE_URL"):
        return os.environ["DATABASE_URL"]
    if env_file:
        for line in Path(env_file).read_text().splitlines():
            key, _, value = line.partition("=")
            if key.strip().upper() == "DATABASE_URL":
                return value.strip().strip('"').strip("'")
    sys.exit("Set DATABASE_URL or pass --env-file with the app's .env")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-file")
    args = ap.parse_args()
    with psycopg.connect(database_url(args.env_file)) as conn:
        cur = conn.execute(f"select id, created_at, {', '.join(ANSWERS)} from survey_responses "
                           "where visitor_id not like 'TEST%' order by id")
        survey = pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])
        cur = conn.execute("""select r.response_id, r.product_id, r.category, r.stars, r.smelled, r.shown_rank,
                                     r.wildcard, r.predicted_rating, r.model_version, r.created_at
                              from product_ratings r join survey_responses s on s.id = r.response_id
                              where s.visitor_id not like 'TEST%' order by r.id""")
        ratings = pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])
    survey.insert(0, "user_id", "APP" + survey.pop("id").astype(str).str.zfill(5))
    ratings.insert(0, "user_id", "APP" + ratings.pop("response_id").astype(str).str.zfill(5))
    cat = catalog().set_index("product_id")
    unknown = ~ratings.product_id.isin(cat.index)
    ratings = ratings[~unknown].rename(columns={"stars": "rating", "created_at": "rated_at"})
    ratings["product"] = ratings.product_id.map(cat.name)
    ratings["tags"] = ratings.product_id.map(cat.tags)
    for f in FAMILIES:
        ratings[f] = ratings.product_id.map(cat[f])
    survey.to_csv(DATA / "app_survey.csv", index=False)
    ratings.to_csv(DATA / "app_ratings.csv", index=False)
    print(f"app data: {len(survey)} survey responses, {len(ratings)} ratings from {ratings.user_id.nunique()} of them"
          + (f" ({unknown.sum()} ratings of products no longer in the catalog dropped)" if unknown.any() else ""))
    if len(ratings):
        print("stars given:", ratings.rating.value_counts().sort_index().to_dict(),
              f"| smelled: {ratings.smelled.mean():.0%}")


if __name__ == "__main__":
    main()
