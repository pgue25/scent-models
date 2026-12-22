# Data

Both files are built by scripts in this folder from public sources. Raw downloads go to
`data/raw/` (git-ignored).

## amazon_clean.csv (REAL people x perfumes)

Built by `build_amazon.py` from [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/)
(McAuley Lab, UCSD) plus the Fragrantica Kaggle file for accords.

| step | reviews | reviewers |
|---|---|---|
| fragrance reviews (Beauty & Personal Care + All Beauty, category "Fragrance") | 1,057,403 | 828,849 |
| talks about the smell | 669,197 | 542,650 |
| no shipping / price / damage / fake words | 503,622 | 420,250 |
| reviewers with 3+ such reviews, not all the same stars | 40,522 | 8,927 |
| product matched to Fragrantica (46% of products) | | 3,054 |
| **reviewers with 7+ matched reviews** | **2,789** | **264** |

One row per (person, perfume). Columns: `user_id`, `parent_asin` (Amazon product),
`split` (30% of each person's ratings are `test`, seed 0), `rating` (1-5, the outcome),
`brand`, `perfume`, `gender`, `fra_rating` and `fra_count` (Fragrantica average and number of
ratings), `accords` (top 5 Fragrantica accords, `;`-separated).

Stars: 58% 5, 19% 4, 12% 3, 5% 2, 5% 1. Matching was checked by hand on 30 random products
(about 27 right; errors are mostly a flanker matched to the original perfume).
Guessing accords from Amazon text was only 43% accurate, so unmatched products are dropped.

## kaggle_products.csv (REAL, perfumes only)

Built by `build_kaggle.py` from the Kaggle Fragrantica archive (`fra_perfumes.csv`, put in
`data/raw/`). 63,769 perfumes: brand, perfume, gender, average rating, number of ratings,
top-5 accords, and top/middle/base notes. **No per-user data**: models on it are product-level.
Models use perfumes with 50+ ratings (24,486). Check the Kaggle dataset's licence before
sharing this file outside the class.

## amazon_candles.csv (REAL people x scented candles)

Built by `build_candles.py` from Amazon Reviews 2023, Home_and_Kitchen (streamed, ~11 GB, once).
Same smell / junk / flat-rater filters as the perfume file, so the counts compare directly.

| step | reviews | reviewers |
|---|---|---|
| products in the "Candles & Holders > Candles" tree | 39,950 products | |
| minus birthday / flameless / LED / unscented | 31,433 products | |
| their reviews | 351,155 | 303,433 |
| talks about the smell | 215,171 | 185,683 |
| no shipping / price / damage / fake words | 168,040 | 147,682 |
| reviewers with 3+ such reviews, not all the same stars | 8,163 | 1,960 |
| ... of which 7+ reviews | 1,705 | 165 |
| candle title names a scent (then 3+ again, not all same stars) | **4,921** | **1,230** |
| ... of which 7+ reviews | **884** | **93** |

One row per (person, candle). Columns: `user_id`, `parent_asin`, `split` (30% of each person's
ratings are `test`, seed 0), `rating` (1-5, the outcome), `n_ratings` (the person's count;
filter `>= 7` to match the perfume rule), `product` (title), `tags` (`;`-separated).
Stars: 49% 5, 16% 4, 14% 3, 10% 2, 11% 1 (harsher than perfumes).

Scent tags come from the candle's **title only**, using 18 keyword groups named like
Fragrantica accords (citrus, aquatic, fresh, green, aromatic, floral, fruity, coconut, vanilla,
sweet, warm spicy, woody, smoky, earthy, amber, musky, powdery, coffee). Material words
(coconut wax, wood wick, WoodWick, cotton wick) are ignored. Hand check of 30 random candles:
about 25 fully right, the rest miss a note or pick up a wrong one (e.g. "Red Maple" tagged sweet).
Candle titles usually name the scent, which is why this works far better than the 43% for
perfume text. Using the bullet points as well would keep 1,744 people (144 with 7+), but the
hand check found those tags wrong 4 times out of 4, so they are not used.

## synthetic_*.csv (SYNTHETIC: fake survey takers, real perfumes and candles)

Built by `build_synthetic.py` (no download; learns from `amazon_clean.csv` and
`amazon_candles.csv`). Fake people fill out the "Find Your Scent" Google Form (gender, age range,
employment, wear frequency, and the three 1-4 ranking grids) and rate 10 real perfumes and 10
real candles. For demo and development only, never for validation. The script's docstring says
which settings are LEARNED from Amazon and which are MADE UP; its printout is
`synthetic_build_output.txt`.

Each grid has one option per scent family (fresh, floral, woody, sweet). Products get family
shares from their accords or title tags through a hand-made map (`FAMILY_OF` in the script).

Amazon cannot pin down how much scent taste moves stars: any taste strength from 0 to 0.6 gives
simulated reviewers the same split-half taste agreement as the real ones. So three versions are
written, `L` = `none` (0: taste explains none of the liking), `amazon_max` (0.6, the most Amazon
allows: taste explains 9% of liking for perfumes, 13% for candles) and `strong` (1.5, MADE UP:
38% / 48%). Product quality varies little on Amazon (sd 0.11-0.14 stars), and so it does here.

| file | one row per | rows |
|---|---|---|
| `synthetic_L_survey.csv` | person | 1,000 |
| `synthetic_L_ratings.csv` (`split`: 30% of people are test) | (person, product) | 20,000 |
| `synthetic_L_truth.csv` (ANSWER KEY: true taste and generosity; models must not read it) | person | 1,000 |

## app_survey.csv, app_ratings.csv (REAL app users; git-ignored)

Built by `build_app_ratings.py` from the app's database (pipai-group-2, `ratings_schema.sql`):
everyone who took the survey in the app and saved at least one star rating. Visitor ids starting
with `TEST` are skipped, as are ratings of products no longer in the catalog. `user_id` is
`APP` + the survey response id; `created_at` is when the survey was taken (`export/retrain.py`
holds out the newest 30% of people as test). Family shares come from the same catalog as the
app's `recommender.py`. Not committed: they are answers from real people.

| file | one row per |
|---|---|
| `app_survey.csv` | survey response (16 answers + `created_at`) |
| `app_ratings.csv` | (response, product rated): stars as `rating`, `smelled`, `shown_rank`, `wildcard`, `predicted_rating`, `model_version` |
