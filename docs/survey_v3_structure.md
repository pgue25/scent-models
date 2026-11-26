# Survey v3: structure (draft, 2026-11-26)

**Goal:** test the one pattern both datasets found, **fresh / citrus vs sweet / vanilla / musk**,
on people who rate everything, and leave room to find other directions Amazon missed.

Two changes from earlier drafts, both forced by the Amazon results:
1. **Everyone rates every item.** Amazon buyers only rated what they chose (58% 5 stars), so
   taste had nothing to explain. Here nobody can skip what they would not buy.
2. **The perfumes are described, not named.** Most people have smelled only 3 or 4 named
   products, so a named grid leaves nothing to hide and predict. Every respondent instead rates
   10 short descriptions written from real Fragrantica perfumes (notes only, no brand). Each one
   links back to a real product for recommendations.

Target: **80+ responses** (60 is the floor for a 70/30 split by person). About 6 minutes on a phone.

---

## Section 0. About you (4 questions, about 30 seconds)

| question | answers | used for |
|---|---|---|
| Age | under 18 / 18-24 / 25-34 / 35+ | describe the sample; control in models |
| Which fragrance section do you usually shop? | women's / men's / both / neither | control; Fragrantica shows gender explains a lot of ratings |
| How often do you wear a scent? | daily / weekly / rarely / never | control; separates enthusiasts from casual users |
| Do you buy scented candles or home scents? | yes / no | context for candle products later |

## Section 1. Everyday smells (17 items, 1 to 6, about 2 minutes)

Wording: *"Imagine a perfume, cologne or candle that smells like this. How much would you like it?"*
1 = Hate it ... 6 = Love it. No neutral middle. A "Don't know this smell" box per row.
Order randomised per person.

| block | items | why |
|---|---|---|
| **Fresh / citrus side (6)** | Orange peel · Lemon zest · Ocean breeze · Fresh mint · Fresh-cut grass · Rain on pavement | anchors one end of the axis; 6 items so the side is measured reliably even after weak items are dropped |
| **Sweet / vanilla / musk side (6)** | Vanilla · Caramel · Cotton candy · Baby powder · Warm skin / cozy sweater · Coconut | anchors the other end; baby powder and cozy sweater stand in for "powdery" and "musky", which most people cannot name |
| **Other directions (5)** | Roses · Cedar wood / pencil shavings · Campfire smoke · Cinnamon & clove · Black pepper | floral, woody/smoky and spicy, so the survey can find a second axis if there is one |
| attention check (1) | "For this row, choose 5" | drop careless responses |

Clean laundry is left out on purpose: it sits between fresh and musk, so it would blur the axis.
If you want it back, it is a good test of which side "clean musk" falls on.

## Section 2. Pick one (6 pairs, about 30 seconds)

*"Which would you rather smell like?"* Forced choice. These cancel out people who rate
everything high, and they measure the axis directly.

| crosses the axis (4) | other directions (2) |
|---|---|
| Orange peel **or** Vanilla | Roses **or** Cedar wood |
| Ocean breeze **or** Baby powder | Campfire smoke **or** Fresh mint |
| Fresh mint **or** Caramel | |
| Lemon zest **or** Cotton candy | |

## Section 3. Style (2 questions)

1. I like a scent that is: light and close to the skin / noticeable across the room
2. I would mostly use it: on myself / in my home / both

## Section 4. Rate these perfumes (10 descriptions, 1 to 5, about 2 minutes) — THE OUTCOME

*"Here is a perfume described by its main notes. How much do you think you would like it?"*
1 = Not for me at all ... 5 = I would love it. Required for all 10. Order randomised.

| # | side | description shown (top, middle, base notes) | real perfume behind it |
|---|---|---|---|
| A | fresh | Lime, bergamot, sea notes, rosemary, white musk, cedar | Armani Acqua di Gio (men) |
| B | fresh | Sicilian lemon, green apple, bamboo, jasmine, cedar | D&G Light Blue (women) |
| C | fresh | Orange, grapefruit, pepper, vetiver, cedar | Hermes Terre d'Hermes (men) |
| D | sweet | Blackcurrant, pear, iris, praline, vanilla, tonka bean | Lancome La Vie Est Belle (women) |
| E | sweet | Coconut, plum, almond, jasmine, vanilla, sandalwood, musk | Dior Hypnotic Poison (women) |
| F | sweet | Pear, pink pepper, coffee, jasmine, vanilla, patchouli | YSL Black Opium (women) |
| G | floral | Peony, lychee, rose, magnolia, cedar | Chloe Eau de Parfum (women) |
| H | spicy | Clove, pepper, cinnamon, carnation, incense, sandalwood | YSL Opium (women) |
| I | woody / leather | Lavender, nutmeg, violet leaf, leather, vetiver | Dior Fahrenheit (men) |
| J | bridge | Lemon, bergamot, neroli, cedar, tonka bean, musk | Versace Pour Homme (men) |

All 10 are among the most-rated perfumes on Fragrantica, so their notes are well documented.
J mixes both sides on purpose: it tests whether the axis is a straight line or two separate likes.

## Section 5. Real products you have smelled (optional grid, 1 to 5)

12 very common products (for example Dior Sauvage, Bleu de Chanel, Acqua di Gio, Old Spice
Original, Axe Body Spray, Victoria's Secret Bombshell, Bath & Body Works Japanese Cherry Blossom,
Ariana Grande Cloud, Yankee Candle Clean Cotton, Bath & Body Works Mahogany Teakwood).
Leave blank if never smelled. Used only as a real-world check that described liking matches
smelled liking (Acqua di Gio appears in both on purpose).

## Section 6. Optional

- Up to 3 scented products you already love (free text).

---

## How each part feeds the models

| model | input | outcome | test |
|---|---|---|---|
| **Clustering** | Sections 1 + 2, each person centered on their own average | none | Do 2 groups appear along the fresh vs sweet axis? Train elbow vs test elbow from trained centers (70/30 split of people), plus silhouette and resampling stability. |
| **Regression** | Sections 0-3 + the perfume's notes/accords + the person's 7 visible perfume ratings | Section 4 rating minus the person's own average | 70/30 split of people. For each test person, hide 3 of the 10 perfumes at random (20 draws), predict them. |
| **Decision tree** | same | Section 4 rating above the person's own average, yes/no | same split; confusion matrix, accuracy, balanced accuracy |
| **Quiz trimming** | Section 1 + 2 | — | keep about 8 smells and 3 pairs for the app: the ones that spread people out, do not duplicate each other, and help predict Section 4 |

Baselines:
- the perfume's average rating among training people (what the app does with no quiz);
- **word overlap**: count how many smells the person rated 5-6 appear as notes in the
  description. Both sections use words like "vanilla" and "lemon", so a model has to beat this
  to show it learned taste rather than word matching.

## Known weaknesses (stated now so the results can be read honestly)

- Rating a description is not smelling the perfume. It measures how people react to note
  names. Section 5 is the check on that.
- Some smell words appear in both sections (vanilla, cedar, pepper), which inflates their link;
  the word-overlap baseline is there for that.
- A class sample (friends of NYU students) is young and urban; say so.
- 80 people x 10 perfumes = 800 ratings, similar in size to the Amazon test, but complete:
  every person rates every perfume.
