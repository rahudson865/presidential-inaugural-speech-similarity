"""Compare the vocabulary and document similarity of U.S. inaugural addresses."""
import argparse
from pathlib import Path
import json
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent
SPOTLIGHT = ("1789-Washington", "1865-Lincoln", "1933-Roosevelt", "1961-Kennedy")


def normalize_document(text, tokenize, stop_words, lemmatize):
    return " ".join(lemmatize(token) for token in tokenize(text.lower())
                    if token.isalpha() and token not in stop_words)


def load_corpus(end_year):
    import nltk
    from nltk.corpus import inaugural, stopwords
    from nltk.stem import WordNetLemmatizer
    from nltk.tokenize import word_tokenize

    # Probe resources first, and only request missing packages.
    def ensure(probe, packages):
        try:
            probe()
        except LookupError:
            for package in packages:
                if not nltk.download(package, quiet=True):
                    raise RuntimeError(f"Could not download NLTK resource {package}.")
            probe()

    ensure(inaugural.fileids, ["inaugural"])
    ensure(lambda: stopwords.words("english"), ["stopwords"])
    lemmatizer = WordNetLemmatizer()
    ensure(lambda: lemmatizer.lemmatize("words"), ["wordnet"])
    ensure(lambda: word_tokenize("A sentence."), ["punkt", "punkt_tab"])
    ids = [sid for sid in sorted(inaugural.fileids()) if int(sid[:4]) <= end_year]
    stop_words = set(stopwords.words("english")) | {"must"}
    records = [(Path(sid).stem, inaugural.raw(sid)) for sid in ids]
    normalized = [normalize_document(text, word_tokenize, stop_words, lemmatizer.lemmatize)
                  for _, text in records]
    return records, normalized


def vectorize(normalized):
    if len(normalized) < 2 or any(not text.strip() for text in normalized):
        raise ValueError("At least two nonempty normalized documents are required.")
    bow = CountVectorizer(max_features=2000)
    tfidf = TfidfVectorizer(max_features=2000)
    counts = bow.fit_transform(normalized)
    weights = tfidf.fit_transform(normalized)
    if np.any(np.asarray(weights.getnnz(axis=1)) == 0):
        raise ValueError("At least one document has no vectorized terms.")
    return counts, bow.get_feature_names_out(), weights, tfidf.get_feature_names_out()


def pair_rankings(labels, matrix):
    return sorted(((labels[i], labels[j], float(matrix[i, j]))
                   for i, j in combinations(range(len(labels)), 2)),
                  key=lambda item: (-item[2], item[0], item[1]))


def analyze(records, normalized, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output.mkdir(parents=True, exist_ok=True)
    labels = [name for name, _ in records]
    if len(labels) != len(normalized) or len(labels) != len(set(labels)):
        raise ValueError("Each document requires a unique label and normalized text.")
    counts, count_terms, weights, weight_terms = vectorize(normalized)
    count_df = pd.DataFrame(counts.toarray(), index=labels, columns=count_terms)
    weight_df = pd.DataFrame(weights.toarray(), index=labels, columns=weight_terms)
    count_df.to_csv(output / "bag_of_words.csv", index_label="speech")
    weight_df.to_csv(output / "tfidf.csv", index_label="speech")

    # TF-IDF with Euclidean Ward linkage reproduces the original clustering method.
    z = linkage(weights.toarray(), method="ward")
    pd.DataFrame(z, columns=["cluster_a", "cluster_b", "merge_distance", "new_cluster_size"]).to_csv(
        output / "linkage.csv", index=False)
    fig, ax = plt.subplots(figsize=(max(10, len(labels) * .28), 7))
    dendrogram(z, labels=labels, leaf_rotation=90, leaf_font_size=8,
               color_threshold=.7 * float(z[:, 2].max()), above_threshold_color="#8c99a5", ax=ax)
    ax.set(title="Hierarchical clustering of inaugural speeches (TF-IDF + Ward)",
           ylabel="Ward merge distance", xlabel="Speech")
    fig.tight_layout()
    fig.savefig(output / "dendrogram.png", dpi=170)
    plt.close(fig)

    # Explicit cosine similarity is an extension, not a substitute for Ward distance.
    similarities = cosine_similarity(weights)
    pd.DataFrame(similarities, index=labels, columns=labels).to_csv(output / "cosine_similarity.csv",
                                                                     index_label="speech")
    pd.DataFrame(pair_rankings(labels, similarities), columns=["speech_a", "speech_b", "cosine_similarity"]).to_csv(
        output / "ranked_pairs.csv", index=False)
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * .24), max(7, len(labels) * .24)))
    im = ax.imshow(similarities, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    ax.set_title("TF-IDF cosine similarity between inaugural addresses")
    fig.colorbar(im, ax=ax, label="Cosine similarity", fraction=.046, pad=.03)
    fig.tight_layout()
    fig.savefig(output / "similarity_heatmap.png", dpi=160)
    plt.close(fig)

    terms = []
    for label in labels:
        ranked = weight_df.loc[label].sort_values(ascending=False)
        for rank, (term, value) in enumerate(ranked[ranked > 0].head(15).items(), 1):
            terms.append((label, rank, term, value))
    pd.DataFrame(terms, columns=["speech", "rank", "term", "tfidf"]).to_csv(
        output / "distinctive_terms.csv", index=False)
    spotlight = [label for label in SPOTLIGHT if label in labels]
    if spotlight:
        fig, axes = plt.subplots(1, len(spotlight), figsize=(4.2 * len(spotlight), 5.2), squeeze=False)
        maximum = max(float(weight_df.loc[label].max()) for label in spotlight)
        for ax, label in zip(axes.flat, spotlight):
            s = weight_df.loc[label].sort_values(ascending=False)
            s = s[s > 0].head(8)
            ax.barh(s.index, s.values, color="#345f87")
            ax.invert_yaxis()
            ax.set(title=label, xlabel="TF-IDF weight", xlim=(0, maximum * 1.1))
        fig.tight_layout()
        fig.savefig(output / "spotlight_terms.png", dpi=170)
        plt.close(fig)

    pd.DataFrame({"speech": labels,
                  "year": [int(label[:4]) for label in labels],
                  "raw_characters": [len(text) for _, text in records],
                  "normalized_tokens": [len(text.split()) for text in normalized]}).to_csv(
        output / "speech_inventory.csv", index=False)
    summary = {"documents": len(labels), "first_speech": labels[0], "last_speech": labels[-1],
               "bag_of_words_features": len(count_terms), "tfidf_features": len(weight_terms),
               "ward_merges": len(z), "cosine_pairs": len(labels)*(len(labels)-1)//2}
    (output / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--end-year", type=int, default=2025)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    print("Loading NLTK inaugural address corpus...", flush=True)
    records, normalized = load_corpus(args.end_year)
    if args.end_year == 2025 and len(records) != 60:
        print(f"Note: this corpus has {len(records)} eligible documents; the original notebook recorded 60.", flush=True)
    print("Computing text features, clusters, and similarities...", flush=True)
    summary = analyze(records, normalized, args.output)
    print(json.dumps(summary, indent=2))
    print(f"Complete. Outputs saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()
