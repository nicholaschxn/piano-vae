"""Figures for codebook analysis. Every function returns the matplotlib Figure."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Ranges are half-open [lo, hi).
VELOCITY_BINS = {"ppp/pp (1-31)": (1, 32), "p (32-47)": (32, 48), "mp (48-63)": (48, 64),
                 "mf (64-79)": (64, 80), "f (80-95)": (80, 96), "ff/fff (96-127)": (96, 128)}
RMS_BINS = {"silent (<0.01)": (0.0, 0.01), "quiet (0.01-0.05)": (0.01, 0.05),
            "soft (0.05-0.1)": (0.05, 0.1), "medium (0.1-0.2)": (0.1, 0.2),
            "loud (0.2-0.4)": (0.2, 0.4), "very loud (0.4+)": (0.4, np.inf)}
ONSET_BINS = {"onset (<0.05 s)": (0.0, 0.05), "attack (0.05-0.1 s)": (0.05, 0.1),
              "decay (0.1-0.3 s)": (0.1, 0.3), "sustain (0.3-0.5 s)": (0.3, 0.5),
              "long sustain (>0.5 s)": (0.5, np.inf)}


def usage_distribution(counts: np.ndarray, title: str = ""):
    """Token counts sorted from most to least used."""
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(np.arange(len(counts)), np.sort(counts)[::-1], width=1.0, color="steelblue")
    ax.set(xlabel="Token rank", ylabel="Count", title=title or "Token usage")
    dead = int((counts == 0).sum())
    ax.text(0.99, 0.95, f"{dead} unused", transform=ax.transAxes, ha="right", va="top")
    fig.tight_layout()
    return fig


def embed_codebook(vectors: np.ndarray, method: str = "umap", seed: int = 42) -> np.ndarray:
    """2-D embedding of codebook vectors with UMAP or t-SNE."""
    if method == "umap":
        import umap
        return umap.UMAP(n_components=2, random_state=seed).fit_transform(vectors)
    if method == "tsne":
        from sklearn.manifold import TSNE
        return TSNE(n_components=2, random_state=seed, perplexity=30).fit_transform(vectors)
    raise ValueError(f"unknown method {method!r}")


def codebook_embedding(embedding: np.ndarray, counts: np.ndarray, title: str = ""):
    """Scatter of a 2-D codebook embedding coloured by log usage."""
    fig, ax = plt.subplots(figsize=(7, 6))
    sc = ax.scatter(embedding[:, 0], embedding[:, 1], c=np.log1p(counts), s=12, cmap="viridis")
    fig.colorbar(sc, ax=ax, label="log(1 + usage)")
    ax.set(title=title, xticks=[], yticks=[])
    fig.tight_layout()
    return fig


def token_condition_heatmap(df: pd.DataFrame, codebook: int, feature: str, bins: dict,
                            usage_counts: np.ndarray, only_sounding: bool = True, log: bool = False):
    """For each feature range (row), the share of frames in that range that emit each token
    (columns, ordered by overall usage)."""
    col = f"token_cb{codebook}"
    data = df[df["notes_active"] > 0] if only_sounding else df
    size = len(usage_counts)
    matrix = np.zeros((len(bins), size))
    for i, (lo, hi) in enumerate(bins.values()):
        subset = data.loc[(data[feature] >= lo) & (data[feature] < hi), col]
        if len(subset):
            matrix[i] = np.bincount(subset, minlength=size) / len(subset)
    matrix = matrix[:, np.argsort(usage_counts)[::-1]]
    if log:
        matrix = np.log1p(matrix * 1000)

    fig, ax = plt.subplots(figsize=(14, 4))
    im = ax.imshow(matrix, aspect="auto", interpolation="none", cmap="viridis")
    fig.colorbar(im, ax=ax, label="log share" if log else "Share of frames")
    ax.set_yticks(range(len(bins)), list(bins))
    ax.set(xlabel="Token rank (most to least used)",
           title=f"Codebook {codebook}: token usage by {feature.replace('_', ' ')}")
    fig.tight_layout()
    return fig


def pitch_class_heatmap(pitched: pd.DataFrame, codebook: int, usage_counts: np.ndarray):
    """For each token (column), the distribution over pitch classes of the keys sounding when it is emitted."""
    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    counts = pd.crosstab(pitched["pitch_class"], pitched[f"token_cb{codebook}"])
    counts = counts.reindex(index=range(12), columns=range(len(usage_counts)), fill_value=0).to_numpy()
    shares = np.divide(counts, counts.sum(0, keepdims=True), out=np.zeros_like(counts, dtype=float),
                       where=counts.sum(0, keepdims=True) > 0)
    shares = shares[:, np.argsort(usage_counts)[::-1]]

    fig, ax = plt.subplots(figsize=(14, 4))
    im = ax.imshow(shares, aspect="auto", interpolation="none", cmap="viridis")
    fig.colorbar(im, ax=ax, label="Share of token's appearances")
    ax.set_yticks(range(12), names)
    ax.set(xlabel="Token rank (most to least used)", title=f"Codebook {codebook}: pitch class per token")
    fig.tight_layout()
    return fig
