# Synthetic quiz takers (SYNTHETIC: demo and development only)

The Amazon data has real people and real perfumes but no quiz answers, so it cannot test the
app's actual flow: **quiz answers in, top 3 perfumes out**. This folder adds fake quiz takers so
that flow can be built, demoed and debugged end to end.

**This is not validation.** The models here can only find what the generator put in. The course
requires a model validated on real held-out data, so the real-data results in `RESULTS.md`
(and real survey responses, when they arrive) are what counts. Every output from this data says
SYNTHETIC on its first line.

## What is in it

Built by `data/build_synthetic.py` (seed 0, about 5 seconds):

| file | one row per | contents |
|---|---|---|
| `data/synthetic_ratings.csv` | (person, perfume) | same columns as `amazon_clean.csv`; `split` holds out 30% of **people** |
| `data/synthetic_quiz.csv` | person | the 9 everyday-smell answers of the v1 quiz, 1 to 6 |
| `data/synthetic_truth_people.csv` | person | ANSWER KEY: persona, ideal point, leniency, answer style |
| `data/synthetic_truth_ratings.csv` | (person, perfume) | ANSWER KEY: noise-free utility |

1,000 people, 10,154 ratings, 1,684 of the 1,725 real Fragrantica-matched perfumes. The split is by
person (not by rating as on Amazon) because a new app user has only quiz answers, no ratings.

## How a rating is made

1. **Scent space (from real data).** Each real perfume gets a 3-D position from PCA of its 20
   accord flags: woody/aromatic vs sweet/fruity, sweet/vanilla vs fresh/floral, powdery/musky vs citrus.
2. **Personas (made up, placed with real data).** Four personas: fresh & citrus, sweet gourmand,
   floral & powdery, woody & spicy. Each centre is the average position of the real perfumes with
   its anchor accords. A person's ideal point is the centre plus personal spread.
3. **Stars.** latent = leniency + quality x Fragrantica rating + taste x closeness(ideal point, perfume)
   + hidden trait + noise, with closeness = exp(-distance² / 2τ²). Cut points turn the latent into
   1 to 5 stars with exactly the real share of each star.
4. **Quiz.** Each answer is a noisy read of how close the person is to that smell's accords, plus
   an answer style (some people answer 6 to everything), rounded to 1 to 6.
5. **Who rates what.** Each person rates as many perfumes as a real reviewer (resampled), picked by
   real Amazon popularity and tilted toward their taste.

| knob | value | source |
|---|---|---|
| share of 1-5 stars | 5 / 5 / 12 / 19 / 58% | CALIBRATED: equal to real |
| leniency spread | sd 1.2 | CALIBRATED: person averages spread 0.67 (real 0.66) |
| Fragrantica-quality weight | 0.15 | CALIBRATED: corr(stars, Fragrantica rating) 0.04 (real 0.04) |
| ratings per person, perfume popularity | | CALIBRATED: resampled from real |
| scent space, persona centres | | from real perfumes' accords |
| taste weight | 1.0 (`--taste`) | MADE UP |
| personas and shares, person spread, hidden trait 0.5, choice tilt 0.5, quiz noise | | MADE UP |

Share of the latent's variance: leniency 39%, scent taste 27%, noise 27%, hidden trait 7%,
Fragrantica quality 1%.

**The taste weight is the big made-up number.** On real Amazon data scent taste added nothing
measurable, so the real world may be closer to `--taste 0`. With `--taste 0` all three models
fall back to (or below) their baselines, which is the check that they are not finding signal
that is not there.

## Generator vs models

The generator uses a distance-based (ideal-point) utility in a 3-D space the models never see.
No model has that form: the regression and tree use quiz-answer x accord products, and the
clustering uses k-means on quiz answers. The closest is the persona model, because the generator
does have discrete personas; it adds personal spread inside each persona and a hidden trait, so
personas alone cannot reach the ceiling. Model scripts never read the answer key;
`synthetic/check.py` tests this.

## Results (seed 0, 329 test people, 294 with perfumes to rank)

| ranking each test person's rated perfumes | top pick liked (4-5) | top pick is their favourite |
|---|---|---|
| baseline: best-rated perfume | 0.75 | 0.56 |
| regression (quiz + perfume) | 0.85 | 0.72 |
| tree (quiz + perfume) | 0.83 | 0.65 |
| quiz personas (k = 3) | 0.84 | 0.68 |
| oracle (true utility, ceiling) | 0.98 | 0.92 |

- **Regression:** test MAE 0.84 stars vs 0.94 for the average (95% CI on the gain 0.08 to 0.12).
- **Tree:** balanced accuracy 0.59 vs 0.50; plain accuracy 0.66 vs 0.78 for "always liked".
  Without the quiz x accord features the tree splits mostly on how generous someone's answers are.
- **Personas:** train and test elbow both pick k = 3 (silhouette 0.25), but the generator has 4.
  Fresh & citrus and floral & powdery merge into one group (adjusted Rand 0.54 at k = 3, 0.67 at k = 4).
  So the elbow can under-count personas when two of them like similar quiz smells.
- All three beat the best-rated baseline with intervals above zero, and stay well below the oracle.

## Run

```bash
python data/build_synthetic.py            # --people 1000 --taste 1.0 --seed 0
python regression/synthetic/run.py
python tree/synthetic/run.py
python clustering/synthetic/run.py
python synthetic/check.py                 # synthetic vs real, oracle, persona recovery, independence
```

`synthetic/output.txt` and `synthetic/real_vs_synthetic.png` hold the check's output.

## Limits

- Taste strength, persona count and the quiz-to-accord link are guesses. They decide how well
  the models do here, so these numbers say nothing about the real world.
- The quiz-to-accord map (for example vanilla candle to vanilla and sweet) is hand-written.
- Real survey responses should replace the made-up knobs: refit them and print how far off they were.
