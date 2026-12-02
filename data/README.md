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

## synthetic_*.csv (SYNTHETIC: fake people, real perfumes)

Built by `build_synthetic.py` (no download; reads `amazon_clean.csv` to calibrate). For demo and
development of the quiz-to-perfume flow only, never for validation. Details, knobs and which are
MADE UP: `synthetic/README.md`.

| file | rows |
|---|---|
| `synthetic_ratings.csv` (same columns as `amazon_clean.csv`; `split` = 30% of people) | 10,154 ratings, 1,000 people, 1,684 perfumes |
| `synthetic_quiz.csv` (9 everyday-smell answers, 1-6) | 1,000 people |
| `synthetic_truth_people.csv`, `synthetic_truth_ratings.csv` (ANSWER KEY, read only by `synthetic/check.py`) | 1,000 / 10,154 |

`synthetic_build_output.txt` is the build script's printout (calibration and variance shares).

## reviewquiz_*.csv (REAL reviewers, quiz answers INFERRED from their reviews)

Built by `build_review_quiz.py` from `amazon_clean.csv` (264 perfume reviewers) and
`amazon_candles.csv` (495 candle reviewers with 4+ ratings), plus their review text.

- **Real:** the people, the products, the stars, the review text.
- **Inferred:** the 9 quiz answers. For each person, half of their reviews (random, seed 0) are
  read to fill in the quiz; the other half are the ratings the models predict. A rating never
  feeds the answers used to predict it.
- **Made up (same knobs as the synthetic data):** answer style (0.3 from the person's real
  generosity, rest chance) and self-report noise (sd 0.8 answer points).

An answer is 3.5 + how much the person rated products of that smell above their own average,
counting each review that names the smell (e.g. "vanilla", "pine", "laundry") once more, shrunk
toward neutral when there is little evidence. About half of people have any evidence for a given
smell; the rest answer from style and noise only.

| file | one row per | contents |
|---|---|---|
| `reviewquiz_ratings.csv` | (person, product) | the outcome half; same columns as `synthetic_ratings.csv` plus `source` (perfume / candle); `split` holds out 30% of people |
| `reviewquiz_quiz.csv` | person | the 9 inferred answers, 1-6 |
| `reviewquiz_evidence.csv` | person | how many reviews informed each answer |
| `reviewquiz_build_output.txt` | | counts printed by the build |
