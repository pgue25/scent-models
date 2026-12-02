# Results (first run, 2026-11-26)

All numbers come from the `output.txt` next to each script. Data is real (Amazon reviews and
Fragrantica), not synthetic.

## Amazon: 264 people, 2,789 ratings, 30% of each person's ratings held out

| model | test result | vs baseline |
|---|---|---|
| regression (stars) | MAE 0.81 stars, R² 0.13 | baseline (average) MAE 0.89, R² 0.00. Better, 95% CI on the gain 0.06 to 0.13 stars |
| regression without any scent features | MAE 0.79, R² 0.15 | as good as the full model: **scent taste adds nothing measurable yet** |
| decision tree (liked 4-5) | accuracy 0.57, balanced accuracy 0.63 | baseline "always liked" accuracy 0.80, balanced 0.50. The tree separates the classes a little but loses on plain accuracy |
| clustering (taste personas) | train elbow k = 2, test elbow k = 7 (different); silhouette 0.20 | 2 personas: fresh / green / aromatic vs sweet / powdery / musky |
| top pick liked (value) | regression 0.81, tree 0.82, personas 0.78 | most-popular baseline 0.81. No model beats "show the best-rated perfume" yet |

What drives Amazon ratings: mostly the person's own average (how generous they are), then the
perfume's popularity. The scent-taste features rank a few accords (powdery, white floral,
fresh spicy) but the gains are within noise.

## Kaggle / Fragrantica: 24,486 perfumes with 50+ ratings (product level)

| model | test result | vs baseline |
|---|---|---|
| regression (avg rating) | MAE 0.197, R² 0.08 | baseline MAE 0.207. Small but real; ratings only spread 0.26 stars |
| decision tree (4.0+) | accuracy 0.59, balanced 0.59 | baseline 0.52. Stocking the tree's picks: 58% are 4.0+ vs 48% overall |
| clustering (scent families) | train and test elbow both k = 2; silhouette 0.12 | woody / aromatic / citrus / fresh spicy vs sweet / fruity / floral / powdery |

Accords linked to higher ratings: amber, vanilla, earthy, warm spicy. Lower: aquatic, fruity, musky.

## What this means for the quiz

Both datasets find the same main split, on different data: **fresh / green / aromatic / citrus
vs sweet / powdery / musky / floral**. That is the first thing the quiz must measure. In the
survey draft that maps to items like ocean breeze, fresh-cut grass, mint and orange peel on
one side, and vanilla, caramel, baby powder and roses on the other, plus the forced-choice
pairs that cross them.

## Honest caveats

- Amazon stars mix scent with price, gifts and delivery; the text filter removes some of this.
- 264 people is small. Differences under about 0.04 in "top pick liked" are noise.
- None of these models uses quiz answers yet. They show which scent directions matter, which
  is what the new survey has to measure; the app model needs real survey responses.

---

# Rerun with generosity controlled (2026-11-26)

Scripts: `regression/amazon/run_centered.py`, `tree/amazon/run_centered.py`,
`clustering/amazon/run_centered.py` (outputs in `output_centered.txt`).

How: each person's **normal** is their average stars on training ratings, pulled toward the
overall average (4.16) by 3 pseudo-ratings. The target is **stars minus normal**; the tree
predicts **above normal or not** (64% of training rows are above). Taste scores use the same
centered stars and leave the predicted rating out. Test ratings never feed any feature.
Scoring: rank each person's held-out perfumes and check the top one against their real stars
(154 people have 2+ held-out perfumes with different stars). Baseline: rank by the perfume's
Fragrantica average rating. Ties are broken at random and averaged.

| ranking each person's held-out perfumes | top pick is their favourite | top pick liked (4-5) | rank correlation |
|---|---|---|---|
| baseline: perfume's average rating | 0.60 | 0.73 | 0.20 |
| regression, no scent (popularity only) | **0.67** | **0.79** | **0.23** |
| regression, with scent | 0.61 | 0.74 | 0.17 |
| tree, with scent | 0.49 | 0.69 | -0.03 |
| tree, with scent, balanced classes | 0.54 | 0.72 | 0.03 |
| personas (k = 2) | 0.44 | 0.64 | -0.10 |

- **Regression:** with scent, +0.01 over baseline on "top pick is favourite" (95% CI -0.10 to
  +0.11): no gain. The version without scent does better than the one with scent (-0.06, CI
  -0.13 to 0.00). What helps is how many people rated the perfume on Fragrantica (popularity),
  not scent taste.
- **Tree:** the plain tree predicts "above normal" for everyone (accuracy 0.68 = baseline,
  balanced accuracy 0.50). Weighting the classes makes it split on floral, white floral, rose,
  woody and powdery taste: balanced accuracy 0.58, but it ranks perfumes worse than the baseline.
- **Clustering:** 2 personas again (citrus / fresh spicy / white floral vs powdery / sweet /
  vanilla), silhouette 0.22. Train elbow k = 2, test k = 3, and the personas only half come back
  when people are resampled (adjusted Rand 0.48). Ranking by persona is worse than the baseline
  (-0.16 on "top pick is favourite", CI -0.25 to -0.07).

**Bottom line:** once generosity is removed, nothing here shows that a person's past scent
taste (as measured by Fragrantica accords on Amazon purchases) predicts which perfume they will
rate higher. Popularity does. The fresh vs sweet split keeps appearing, so it is a real
difference between people, but on this data it does not turn into better picks. That is not
proof the quiz idea fails: the flaws below could hide a real effect. It does mean the case for
scent-based recommendations has to come from our own survey.

## Every flaw that weakens this experiment

1. **Small sample.** 264 people, 820 test ratings, and only 154 people can be ranked. Most
   have 2 or 3 held-out perfumes, so "top pick is favourite" is often a coin flip between two.
   Differences under about 0.10 are inside the noise.
2. **Few ratings per person.** Median 8 ratings, so a taste score per accord rests on 1 to 3
   perfumes. That noise alone could hide a real taste effect.
3. **Amazon stars are not scent ratings.** They mix in price, gifts, bottle size, delivery and
   fakes. The keyword filter removes some, not all.
4. **Keyword filter errors.** Simple word rules: "smells great, cap broke" is dropped, and a
   review about shipping that says "fresh" may stay.
5. **Matching errors.** About 1 in 10 product matches is wrong (often a flanker matched to the
   original), and only 46% of products matched, so the people left are ones who buy well-known
   brands.
6. **Selection toward picky, frequent reviewers.** Dropping all-5 raters and requiring 7+
   reviews keeps unusual people: heavy perfume buyers who vary their stars.
7. **Buyers, not quiz takers.** These people chose to buy each perfume, so most purchases
   already fit their taste. That squeezes the range of stars (58% are 5) and leaves little for
   taste to explain. Quiz takers rating perfumes they did not choose would vary more.
8. **Accords are coarse.** Top-5 Fragrantica accords, 20 kinds, as yes/no. Two "woody"
   perfumes can smell very different. Notes were not used.
9. **No everyday-smell answers.** None of this tests the quiz link (smell answers to products),
   only whether past perfume ratings predict future ones.
10. **The baseline uses outside data.** Fragrantica's average rating comes from many raters,
    while the person-level models learn from 1,969 ratings. That favours the baseline.
11. **One random split.** Results are from seed 0 only; another split could move numbers by a few points.
12. **Shrinkage choice.** The pull toward the overall average (3 pseudo-ratings) was chosen,
    not tuned.
13. **Time ignored.** Ratings span 2003 to 2023 and tastes change; the split is random, not by date.

---

# SYNTHETIC quiz takers (2026-11-27): demo and development only, NOT validation

Fake people (1,000) with the 9-smell quiz and ratings of the real perfumes, from
`data/build_synthetic.py`. Star shares, leniency spread, ratings per person, popularity and the
weak link to Fragrantica rating are calibrated on the Amazon data; how much scent taste drives
stars is MADE UP (taste weight 1.0). Split: 30% of people held out, who are seen only through
their quiz answers. Details: `synthetic/README.md`.

**Quiz only (2026-12-01).** The models now predict a rating from the 9 quiz answers alone: each
answer, and each answer x the scent family being rated. No product facts (popularity, Fragrantica
rating). Baselines are the plain ones: the average rating (regression), "always liked" (tree), one
group (personas). For ranking, the average gives every perfume the same score, so its order is a
coin flip.

| test people (329; 294 with perfumes to rank) | error / accuracy | top pick liked | top pick is favourite |
|---|---|---|---|
| baseline: average rating | MAE 0.94 | 0.75 | 0.55 |
| regression (quiz only) | MAE 0.85 (gain 0.07 to 0.10) | 0.83 (gain 0.04 to 0.11) | 0.67 |
| baseline: always liked | accuracy 0.78, balanced 0.50 | | |
| tree (quiz only) | accuracy 0.66, balanced 0.59 | 0.83 (gain 0.06 to 0.10) | 0.65 |
| baseline: one group | | 0.78 | 0.61 |
| quiz personas (k = 3) | | 0.84 (gain 0.00 to 0.11) | 0.67 |

Ranges are 95% intervals on the gain over the baseline. The earlier version with product facts
scored 0.85 / 0.83 / 0.84 top pick liked against a best-rated baseline of 0.75, so dropping the
product facts costs almost nothing.

- All three beat the baseline with 95% intervals above zero and stay well below the oracle.
- With the taste weight set to 0 (closer to what the real Amazon data showed), all three fall to
  or below the baseline (top pick liked 0.71 to 0.74 vs 0.79), so they are not inventing signal.
- The elbow picks k = 3 on both train and test, but the generator has 4 personas: two with similar
  quiz tastes (fresh & citrus, floral & powdery) merge. Adjusted Rand with the true personas 0.54.
- What this shows: the quiz-to-perfume pipeline works end to end and can find taste when it is
  there. Whether it is there for real people is still open; only the survey can answer that.

# Real reviewers with quiz answers inferred from their reviews (2026-12-01)

Instead of made-up personas, the quiz takers are 759 real Amazon reviewers (264 perfume, 495
candle). Half of each person's reviews are read to infer how they would answer the 9 quiz
questions; the models (unchanged, quiz only) predict their real stars on the other half.
30% of people are held out. Outputs: `*/synthetic/output_reviews.txt`.

| test people (228; 167 with products to rank) | error / accuracy | top pick liked |
|---|---|---|
| baseline: average rating | MAE 1.03 | 0.66 |
| regression (quiz only) | MAE 1.03 (gain -0.01 to 0.00) | 0.68 (gain -0.05 to 0.07) |
| baseline: always liked | accuracy 0.75, balanced 0.50 | |
| tree (quiz only) | accuracy 0.41, balanced 0.56 | 0.67 (gain -0.02 to 0.04) |
| baseline: one group | | 0.66 |
| quiz personas (k = 2, silhouette 0.11) | | 0.66 (gain -0.06 to 0.06) |

**No model beats its baseline.** The reason is in the data, not the models: even with the noise
and answer style turned off, a person's taste read from one half of their reviews does not
predict the other half (correlation -0.01 for perfumes, -0.02 for candles). This matches the
earlier Amazon finding that scent taste adds nothing measurable to star ratings, and it matches
the synthetic data run with taste set to 0. So the made-up personas (taste weight 1.0) are the
optimistic case; real reviewing behaviour looks like the no-taste case.

# Ordered logit: a star distribution per person (2026-11-26)

Script: `ordinal/amazon/run.py` (output in `ordinal/amazon/output.txt`). Kaggle is not run:
it has only per-perfume averages, not individual star ratings, so there is nothing ordinal to model.

How: a hidden liking score `y* = b·person_avg + beta·match_total + g1·fra_rating + g2·log(fra_count) + logistic noise`,
cut into 1-5 stars by four fitted cut points (statsmodels `OrderedModel`). `person_avg` is the
person's average on training ratings (leave-one-out for training rows). `match_total` adds up
the person's taste (their stars minus their average) for each accord the perfume has. A persona
version (k-means on taste profiles, k = 2 by the train elbow) uses the persona's taste instead.
Test ratings never feed any input. Predicted stars = sum of k·P(k); P(liked) = P(4) + P(5).

**In-sample, scent is "significant".** beta(scent match) = 0.079 (z 2.13, p = 0.033, 95% CI
0.006 to 0.152): one star of extra liking on one accord raises the odds of a higher rating by
8%. Generosity dominates: one star of personal average multiplies the odds by 3.0. The persona
match is also significant (beta 0.38, p = 0.001), personas fresh spicy / green / aromatic (204
people) vs sweet / powdery / musky (60).

**On the held-out 30%, scent adds nothing.**

| held-out 820 ratings | RMSE | MAE | MAE (median star) | log-loss (liked) | AUC (liked) |
|---|---|---|---|---|---|
| baseline: overall average | 1.095 | 0.891 | 0.732 | 0.505 | 0.500 |
| baseline: person's own average | 1.052 | **0.777** | 0.661 | 0.457 | 0.714 |
| A. generosity + popularity, no scent | **1.002** | 0.793 | 0.655 | **0.447** | **0.726** |
| B. + scent match (main model) | 1.003 | 0.793 | **0.646** | 0.448 | 0.723 |
| C. + 20 accord match terms | 1.017 | 0.800 | 0.670 | 0.453 | 0.706 |
| D. + persona match (k = 2) | 1.005 | 0.794 | 0.659 | 0.448 | 0.722 |

- **Beats the person's-average baseline** on squared error (-0.118 per rating, 95% CI -0.175 to
  -0.062) and log-loss for liked (-0.013, CI -0.026 to -0.000, just clear of zero). Not on
  absolute error: with expected stars it is slightly worse (+0.011, CI -0.013 to +0.035); with
  the median star it ties (-0.003, CI -0.045 to +0.038).
- **The gain comes from popularity and the cut points, not scent.** B minus A (adding scent):
  squared error +0.002 (CI -0.010 to +0.013), log-loss +0.001 (CI -0.002 to +0.004). Personas: also zero.
  The 20-term version overfits and is worse.
- **Ranking each person's held-out perfumes** (154 people): top pick is their favourite 0.66
  vs 0.60 for the best-rated baseline (+0.06, CI -0.02 to +0.14), and the no-scent version
  does a bit better (0.68). Value (MADE UP assumptions): top pick liked 0.83 vs 0.81, about $100
  a month more, within noise.
- **Calibration is good** (`pred_vs_actual.png`): P(liked) of 0.55 to 0.9 matches the actual
  share liked within about 0.06, and the mean predicted distribution matches the real one.
- **The skewed curve works as intended** (`example_person.png`): for the same perfume a tough
  rater (avg 1.6) peaks at 1 star, P(liked) 18%; a generous one (avg 4.7) piles up at 5, P(liked) 86%.
- **Shuffled stars** give AUC 0.50 and baseline-level errors, so the pipeline is not leaking.

**Bottom line:** the ordered logit is a sound way to turn "how generous is this person and how
popular is this perfume" into a calibrated chance they will like it, and it beats the person's
own average on squared error and log-loss. The scent coefficient is positive and in-sample
significant, but it does not improve any held-out number, so we cannot claim scent taste
predicts ratings on this data. Same conclusion as the regression rerun, reached a different way.

## Flaws specific to this model (on top of the 13 above)

14. **In-sample p-values overstate scent.** p = 0.033 for beta and 0.001 for personas come from
    the training fit; the held-out test shows no gain. With four model variants tried, a
    p of 0.03 is also weak evidence by itself.
15. **The persona assignment needed fixing.** A first version let a training row's own rating
    help pick the person's persona, which made personas look very strong in training (p < 0.001,
    chi2 110) and worse on test. Now each row picks its persona from taste with its own rating
    left out; a small leak remains because the k-means centers were fit on full training profiles.
16. **Elbows disagree.** Train elbow k = 2, test elbow k = 7, so k = 2 is a choice, not a clear finding.
17. **Logistic noise and one shared set of cut points** for everyone. People also differ in how
    spread out their stars are (some use only 4 and 5), which the model cannot express; it shifts
    each person's curve but does not reshape it.
18. **Expected stars are not whole stars.** E[k] suits squared error; for absolute error the
    median star is the right prediction, which is why both MAE columns are shown.
19. **`person_avg` is noisier for training rows** (leave-one-out, so one rating fewer, out of
    5 or so) than for test rows, so its fitted weight may be slightly off for test.
