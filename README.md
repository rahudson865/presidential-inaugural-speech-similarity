# U.S. Presidential Inaugural Speech Similarity

**Author:** Reese (Reezy) Hudson  
**Tools:** Python, NLTK, scikit-learn, SciPy, pandas, Matplotlib

## Project overview

This project uses natural language processing to examine similarities and differences in the language of U.S. presidential inaugural addresses. It compares raw word frequency with term frequency–inverse document frequency (TF-IDF), then uses hierarchical clustering to investigate which speeches share similar vocabularies. The emphasis is on quantitative text representation, document comparison, and interpretability rather than political ideology or prediction.

The original analysis was completed as undergraduate Applied AI coursework at the University of Tennessee, Knoxville. This repository preserves the original experiment and adds a reproducible local workflow with explicit cosine similarity, ranked document pairs, and additional visualizations.

## Dataset

The project uses the [NLTK Inaugural Address Corpus](https://www.nltk.org/book/ch02.html), accessed through `nltk.corpus.inaugural`. The saved coursework analyzed 60 addresses spanning 1789–2025. The local workflow defaults to the same end year; the number of records can change if the source corpus is updated.

| Field | Description |
|---|---|
| Speech | Source file identifier, typically year and president |
| Year | Year extracted from the source filename |
| Text | Full inaugural speech |
| Normalized tokens | Lowercase alphabetic tokens after stopword removal and lemmatization |

The NLTK corpus is downloaded automatically when necessary. No full speech dataset is bundled.

## Methodology

1. Retrieve the inaugural addresses from NLTK.
2. Convert to lowercase, tokenize, remove nonalphabetic tokens, filter English stopwords and the custom stopword “must,” and apply WordNet lemmatization.
3. Build a bag-of-words (BoW) matrix limited to 2,000 vocabulary features.
4. Build a TF-IDF matrix limited to 2,000 vocabulary features.
5. Compare frequent and distinctive terms in selected speeches.
6. Use Ward hierarchical clustering with Euclidean distances on the normalized TF-IDF vectors.
7. Extend the original workflow with a cosine similarity matrix, ranked speech pairs, and a corpus inventory.

Bag-of-words measures the number of occurrences of each term. TF-IDF emphasizes words that are comparatively distinctive within the collection, balancing within-document frequency against their prevalence across documents.

Ward linkage minimizes increases in within-cluster variance and uses Euclidean geometry. Cosine similarity instead compares the directions of document vectors. The measures are related for normalized vectors but are not interchangeable with Ward merge distances.

## Recorded coursework results

| Measure | Value |
|---|---:|
| Speeches | 60 |
| Coverage | 1789–2025 |
| Bag-of-words matrix | 60 × 2,000 |
| TF-IDF matrix | 60 × 2,000 |
| Hierarchical merge steps | 59 |

### Distinctive vocabulary

The four selected speeches illustrate how TF-IDF can surface distinctive terms rather than merely the most frequently used words.

| Address | Selected distinctive terms from the original output |
|---|---|
| 1789 — Washington | every, government, ought, public |
| 1865 — Lincoln | war, god, neither, union |
| 1933 — Roosevelt | helped, leadership, discipline, emergency |
| 1961 — Kennedy | let, side, pledge, final |

![Distinctive vocabulary from the original notebook's recorded TF-IDF scores](figures/spotlight_terms.png)

This comparison uses the notebook's rounded top-eight TF-IDF values. It is consistent with the observation that vocabulary can reflect the particular circumstances and themes of an address, although individual word weights do not establish intent or political meaning.

### Hierarchical clustering

![Original Ward clustering dendrogram](figures/original_dendrogram.png)

The original notebook noted that Kennedy (1961) and Johnson (1965) join at a relatively low merge height, suggesting similarity in their weighted vocabularies. The archived dendrogram retains the original threshold of 12. The reproducible script instead uses a relative coloring threshold (70% of the maximum merge distance), which is a visual convention rather than a validated number of clusters.

### Cosine similarity extension

The command-line workflow also compares every unique pair of speech vectors and ranks those pairs by cosine similarity. For 60 documents there are 1,770 unique pairs. The heatmap provides a chronological overview of these similarities, while the CSV supports more detailed inspection. Cosine similarity values from the new workflow are not yet included in the recorded coursework results.

## Applications and limitations

The same methods can support document search, exploratory clustering, and content similarity comparisons in other collections, including internal knowledge bases, reports, and public documents.

The approach does not account for word order, semantic context, irony, or changing word meanings over time. The vectorizer's vocabulary size, stopword list, and lemmatization rules affect results. Document dates and cluster proximity alone do not demonstrate changes in political views or establish causation. Inaugural speeches are a specific genre, not a representative sample of all presidential communication.

## Run locally

Use Python 3.11–3.13. The first run requires internet access to download Python packages and NLTK language resources.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analyze.py
```

By default, results include speeches through 2025. To analyze an earlier subset:

```bash
python analyze.py --end-year 2001
```

Run validation tests:

```bash
python -m unittest discover -s tests
```

## Generated outputs

The script writes new results into `results/`:

| Output | Description |
|---|---|
| `speech_inventory.csv` | Corpus identifiers, years, character counts, and normalized token counts |
| `bag_of_words.csv` | Document-term count matrix |
| `tfidf.csv` | Weighted document-term matrix |
| `linkage.csv` | Ward hierarchy merge table |
| `dendrogram.png` | Hierarchical clustering visualization |
| `cosine_similarity.csv` | Pairwise cosine similarity matrix |
| `ranked_pairs.csv` | Unique speech pairs ranked by similarity |
| `similarity_heatmap.png` | Pairwise similarity visualization |
| `distinctive_terms.csv` | Top weighted vocabulary per address |
| `spotlight_terms.png` | Distinctive vocabulary for selected addresses |
| `run_summary.json` | Document, feature, merge, and pair counts |

## Repository structure

- `notebooks/` — original coursework notebook and recorded outputs
- `figures/` — original dendrogram, recorded vocabulary scores, and a new figure using recorded data
- `analyze.py` — reproducible local analysis workflow
- `docs/methodology.md` — data provenance, methodology, and evaluation limitations
- `tests/` — input, feature, ranking, and workflow tests
- `requirements.txt` — Python package dependencies

Generated local results, downloaded corpora, virtual environments, and IDE settings are excluded from Git.

## References

- [NLTK Book — Accessing Text Corpora and Lexical Resources](https://www.nltk.org/book/ch02.html)
- [NLTK Data repository](https://github.com/nltk/nltk_data)
- [scikit-learn text feature extraction](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction)
- [SciPy hierarchical clustering](https://docs.scipy.org/doc/scipy/reference/cluster.hierarchy.html)

Original lab objectives and guidance were provided as part of undergraduate Applied AI coursework.
