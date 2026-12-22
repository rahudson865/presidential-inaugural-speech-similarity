# Methodology and reproducibility

**Author:** Reese (Reezy) Hudson

## Scope and data provenance
The corpus consists of U.S. presidential inaugural addresses made available through NLTK. The original notebook recorded 60 files, from 1789-Washington through 2025-Trump. The command-line workflow defaults to an end-year filter of 2025, so subsequent new addresses are not automatically included. Corpus revisions can still change individual texts or the number of eligible records.

## Features
Text is lowercased, tokenized using NLTK, filtered to alphabetic terms, stripped of English stopwords and “must,” then noun-lemmatized using WordNet. CountVectorizer and TfidfVectorizer each use up to 2,000 features. TF-IDF uses the vectorizer defaults, including smoothed IDF and L2 normalization. This representation ignores word order.

## Clustering and similarity
Ward linkage is fit on the dense TF-IDF matrix using Euclidean geometry; each row of the linkage matrix identifies two clusters, their merge distance, and the merged cluster size. A lower merge height indicates greater similarity under the linkage criterion. The new workflow also computes cosine similarity, independently of the cluster hierarchy. Each unique unordered document pair is reported once. The dendrogram uses a relative display threshold for coloring, not a statistically selected cluster count.

## Recorded versus extended outputs
The original notebook and dendrogram preserve coursework results; the spotlight figure is constructed from archived, rounded TF-IDF scores. Matrix dimensions and term weights are explicitly labeled as recorded findings. The cosine heatmap, ranked pair list, and new figures are generated locally when the script runs. The new workflow has been tested with synthetic documents, including matrix generation and plotting. Full NLTK corpus execution is required locally.

## Limitations
The corpus is not representative of all political language. Vocabulary differences can reflect changing language practices, historical circumstances, speech lengths, editing, or source transcription. TF-IDF is a relative weighting scheme, not a measure of political ideology. Clustering and cosine similarity describe lexical associations and do not establish causal relationships, authorship, or intent.
