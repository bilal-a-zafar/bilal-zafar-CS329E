# Topic Modeling of Steam Reviews: Thematic Divergence Between Positive and Negative Sentiment

LDA topic modeling on 67,679 Steam game reviews, testing whether thematic content differs systematically by review sentiment. Topic assignment and sentiment are strongly dependent (χ² = 6,615.43, p < 0.001). Purchase-value themes are overrepresented in negative reviews; narrative and quality themes are overrepresented in positive reviews.

![Topic share by review sentiment](figures/topic_by_sentiment.png)

---

## Research question

Steam hosts over 100 million user reviews, a corpus too large for manual content analysis. This project addresses two questions:

1. What latent themes structure Steam review text?
2. Does thematic composition differ between recommending and non-recommending reviews?

The second question determines whether unsupervised topic modeling recovers structure that is diagnostic of sentiment, rather than structure that merely partitions vocabulary.

---

## Data

| | |
|---|---|
| Source | [Steam Reviews (Kaggle)](https://www.kaggle.com/datasets/andrewmvd/steam-reviews/data) |
| Initial sample | 100,000 reviews, balanced 50/50 by recommendation |
| Analytic sample | 67,679 reviews (49.2% positive, 50.8% negative) |
| Unit of observation | One review |

Class balancing was a deliberate design decision due to unbalanced samples producing a substantially weaker chi-square statistic; the balanced specification is reported throughout.


---

## Method

### Preprocessing

Lemmatization (WordNet), tokenization, and English stopword removal. The custom stopword extension retains domain-bearing terms (`game`, `play`) while removing high-frequency discourse markers (`basically`, `honestly`, `literally`) that inflate topic overlap without carrying thematic content.

Bigram and trigram detection via `gensim.Phrases` (`min_count=20`, `threshold=30`). Recovered compounds include `waste_money`, `pay_win`, `voice_acting`, `early_access`, and `level_design`, key multi-word units whose meaning is not compositional from their tokens, and which are informative for the sentiment comparison.

Dictionary filtered from 87,564 to 12,924 terms (`no_below=10`, `no_above=0.4`), removing hapax-adjacent noise and terms too frequent to discriminate between topics.

### Model selection

LDA (`gensim.LdaModel`, `alpha='auto'`, `eta='auto'`, 15 passes). Topic count selected by c_v coherence across K ∈ {8, 10, 12, 15, 18}:

![Coherence by number of topics](figures/coherence_by_k.png)

| K | Coherence |
|---|-----------|
| **8** | **0.4720** |
| 10 | 0.4500 |
| 12 | 0.4499 |
| 15 | 0.4225 |
| 18 | 0.4368 |

Coherence declines past K=8 with a partial recovery at K=18, consistent with fragmentation, so K=8 selected.

### Evaluation

Coherence (c_v) 0.4720; perplexity −7.8572. Topic-sentiment dependence tested by chi-square test of independence on the topic assignment × recommendation contingency table.

---

## Topics

| # | Label | Highest-probability terms |
|---|-------|--------------------------|
| 0 | Vague & Mixed | thing, find, youre, point, first, end |
| 1 | Open World RPGs | fallout, night, child, song, skyrim, far_cry |
| 2 | Technical Issues & Bugs | work, run, issue, bug, fix, fps, crash |
| 3 | Strategy & Building | battle, ship, unit, building, space, city |
| 4 | Action & Combat | level, enemy, weapon, mission, kill, gun |
| 5 | Value & Purchase Decision | play, dont, fun, good, buy, cant, people |
| 6 | Multiplayer & Online | player, mode, multiplayer, friend, server, team |
| 7 | Story & Overall Quality | great, story, gameplay, good, best, character, graphic |

---

## Results

### Topic distribution by sentiment

Share of documents assigned to each topic, by recommendation status:

| Topic | Positive | Negative | Δ (pp) |
|-------|---------:|---------:|-------:|
| 5 — Value & Purchase Decision | 52.8% | 66.0% | −13.2 |
| 7 — Story & Overall Quality | 26.8% | 4.9% | +21.9 |
| 0 — Vague & Mixed | 17.2% | 25.3% | −8.1 |
| 4 — Action & Combat | 2.3% | 1.6% | +0.7 |
| 2 — Technical Issues & Bugs | 0.4% | 1.9% | −1.5 |
| 3 — Strategy & Building | 0.4% | 0.2% | +0.2 |
| 6 — Multiplayer & Online | 0.07% | 0.08% | −0.01 |
| 1 — Open World RPGs | 0.01% | 0.00% | +0.01 |

χ² = 6,615.43, p < 0.001. Topic assignment and sentiment are not independent.

### Interpretation

The dominant asymmetry is between Topic 5 and Topic 7. Value and purchase-decision language appears in roughly two-thirds of negative reviews against half of positive ones, while story and quality language appears in over a quarter of positive reviews against under 5% of negative ones — a 5.5× ratio and the largest single divergence in the table.

This is consistent with an evaluative asymmetry in how dissatisfaction is expressed: negative reviews are framed around the transaction (cost, regret, whether the purchase was justified), while positive reviews are framed around the artifact itself (narrative, craft, quality). Dissatisfaction is articulated in terms of what was spent; satisfaction in terms of what was received.

Topic 2 (technical issues) is directionally as expected (4.8× more prevalent in negative reviews) but its low absolute share limits its contribution to the overall test statistic.

### Secondary lexical signal

Steam censors profanity with heart-glyph substitution, producing a directly observable orthographic marker. Conditional sentiment distribution:

| | Negative | Positive |
|---|---:|---:|
| Contains censored profanity | 71.9% | 28.1% |
| No censored profanity | 48.8% | 51.2% |

The marker shifts the sentiment distribution by roughly 23 percentage points against a near-uniform baseline. It is independent of the topic model and available as a single-feature signal for downstream classification at effectively zero extraction cost.

---

## Limitations

Topic mass is heavily concentrated. Topics 0, 5, and 7 account for approximately 97% of document assignments, leaving Topics 1, 2, 3, 4, and 6 interpretable in their term distributions but negligible in the sentiment comparison. The reported χ² is therefore driven almost entirely by three topics, and the genre-specific and technical topics should not be read as contributing meaningfully to the test.

This concentration is the principal weakness of the specification. Plausible remedies: hierarchical topic modeling to decompose the dominant topics rather than competing with them; more aggressive stopword pruning targeting the high-frequency evaluative vocabulary that anchors Topic 5; or a larger corpus, which may support finer partitions without coherence loss.

Assignment is to the single highest-probability topic per document, discarding the mixed-membership structure LDA produces. A soft-assignment specification would use more of the available information.

---

## Reproduction

```bash
pip install gensim nltk pandas numpy matplotlib seaborn scipy
jupyter notebook bilalzafar_NLP_FINAL_TERM_PROJECT.ipynb
```

NLTK corpora (`stopwords`, `punkt`, `wordnet`) download in-notebook. Full replication requires the Kaggle dataset above, balanced 50/50 by recommendation prior to execution. Random state fixed at 42.

Figures are regenerated with `python make_figure.py`.

---

## Stack

Python · gensim · NLTK · pandas · NumPy · SciPy · matplotlib · seaborn

---

Bilal Zafar — [baz363@utexas.edu](mailto:baz363@utexas.edu) · [LinkedIn](https://linkedin.com/in/bilal-zafar1)
