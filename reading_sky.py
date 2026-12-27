# Copyright (c) 2026 Ananya Shanker
# Released under the MIT License. See the LICENSE file.
"""Reading Sky: turn the books you read this year into a star map.

Edit books.csv, then run:  python reading_sky.py
It prints your stats and saves the map as sky.png.
"""
import sys
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import spacy
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.manifold import MDS
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity

SEED = 21
INK, PAPER = "#0D1A2B", "#F4EEDF"
COLOURS = ["#E9BC62", "#8CC4EE", "#7FD1AE", "#F28FA2", "#B9A0F2", "#F4EEDF"]
MARKERS = ["*", "P", "X", "D", "o", "^", "s", "v"]
COLUMNS = ["title", "author", "country", "year", "pages", "genre", "summary"]


def load(path):
    df = pd.read_csv(path)
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        sys.exit(f"{path} is missing these columns: {', '.join(missing)}")
    if len(df) < 5:
        sys.exit("Add at least 5 books to get a useful map.")
    if df[COLUMNS].isna().any().any():
        sys.exit("Some cells are empty. Fill in every column for every book.")
    return df


def vectors(summaries):
    """Each summary becomes one vector: word vectors averaged with TF-IDF weights."""
    nlp = spacy.load("en_core_web_md")
    docs = [[t for t in nlp(s) if t.is_alpha and not t.is_stop and t.has_vector] for s in summaries]
    if not all(docs):
        sys.exit("One summary is too short. Write one full sentence for each book.")
    tfidf = TfidfVectorizer(analyzer=lambda d: [t.lemma_.lower() for t in d]).fit(docs)
    idf = dict(zip(tfidf.get_feature_names_out(), tfidf.idf_))
    X = np.array([
        np.average([t.vector / np.linalg.norm(t.vector) for t in d], axis=0,
                   weights=[idf[t.lemma_.lower()] for t in d])
        for d in docs
    ])
    X -= X.mean(axis=0)  # remove what every summary shares
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def themes(X):
    """K-means, with the number of groups chosen by silhouette score."""
    fits = {k: KMeans(k, n_init=50, random_state=SEED).fit(X) for k in range(2, min(8, len(X)))}
    best = max(fits, key=lambda k: silhouette_score(X, fits[k].labels_))
    return fits[best].labels_


def diversity(genres):
    """Shannon entropy as a percentage: 100 means perfectly even across genres."""
    p = genres.value_counts(normalize=True)
    return 0 if len(p) == 1 else round(100 * float(-(p * np.log2(p)).sum() / np.log2(len(p))))


def spread(xy, width=0.27, height=0.085, rounds=2000):
    """Nudge stars apart, just enough that their titles do not overlap."""
    xy = xy.copy()
    for _ in range(rounds):
        moved = False
        for i in range(len(xy)):
            for j in range(i):
                dx, dy = xy[i] - xy[j]
                over_x, over_y = width - abs(dx), height - abs(dy)
                if over_x > 1e-6 and over_y > 1e-6:
                    moved = True
                    axis = 0 if over_x / width < over_y / height else 1
                    push = (over_x, over_y)[axis] / 2 * (1 if (dx, dy)[axis] >= 0 else -1)
                    xy[i, axis] += push
                    xy[j, axis] -= push
        if not moved:
            break
    return xy


def draw(df, xy, lines, out):
    xy = spread((xy - xy.min(axis=0)) / (xy.max(axis=0) - xy.min(axis=0)))
    fig, ax = plt.subplots(figsize=(10.8, 13.5), dpi=100, facecolor=INK)
    ax.set_facecolor(INK)
    for a, b in lines:
        ax.plot(*xy[[a, b]].T, color="#C9BD9F", lw=1.2, alpha=0.7, zorder=1)
    for i, genre in enumerate(df.genre.value_counts().index):
        m = (df.genre == genre).to_numpy()
        ax.scatter(*xy[m].T, s=120 + df.pages[m], color=COLOURS[i % len(COLOURS)],
                   marker=MARKERS[i % len(MARKERS)], label=f"{genre} {m.sum()}", linewidths=0, zorder=2)
    for (x, y), title in zip(xy, df.title):
        ax.annotate(textwrap.fill(title, 22), (x, y), xytext=(0, -18), textcoords="offset points",
                    ha="center", va="top", color=PAPER, fontsize=11, zorder=3,
                    path_effects=[pe.withStroke(linewidth=4, foreground=INK)])
    ax.set_xlim(xy[:, 0].min() - 0.16, xy[:, 0].max() + 0.16)
    ax.set_ylim(xy[:, 1].min() - 0.09, xy[:, 1].max() + 0.05)
    ax.axis("off")
    ax.set_title("My reading sky", color=PAPER, fontsize=40, family="serif", pad=24)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False,
              labelcolor=PAPER, fontsize=14, markerscale=0.7)
    fig.savefig(out, facecolor=INK)
    plt.close(fig)


def main(path="books.csv", out="sky.png"):
    df = load(path)
    X = vectors(df.summary)
    S = cosine_similarity(X)
    D = np.clip(1 - S, 0, None)
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0)
    lines = [(int(a), int(b)) for a, b in nx.minimum_spanning_tree(nx.from_numpy_array(D)).edges()]
    xy = MDS(2, metric="precomputed", init="random", n_init=30, random_state=SEED).fit_transform(D)
    df["theme"] = themes(X)

    print(f"{len(df)} books, {df.pages.sum():,} pages, {df.author.nunique()} authors, {df.country.nunique()} countries")
    print(f"Genre diversity: {diversity(df.genre)}%")
    for n, (_, g) in enumerate(df.groupby("theme"), 1):
        print(f"Theme {n}: {', '.join(g.title)}")
    pairs = sorted(((S[i, j], i, j) for i in range(len(df)) for j in range(i + 1, len(df))
                    if df.author[i] != df.author[j]), reverse=True)
    if pairs:
        _, i, j = pairs[0]
        print(f"Most alike, different authors: {df.title[i]} and {df.title[j]}")
    draw(df, xy, lines, out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
