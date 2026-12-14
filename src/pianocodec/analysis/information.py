"""How much does each RVQ stage know about each musical attribute?"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import normalized_mutual_info_score

SCALAR_FEATURES = ["rms", "velocity", "polyphony", "notes_active", "pedal_held",
                   "time_since_last_note", "mean_active_pitch"]
PITCH_FEATURES = ["pitch_class", "octave", "pitch"]


def _discretize(values: pd.Series, bins: int) -> np.ndarray:
    """Quantile-bin continuous features; keep small integer features as-is. NaN -> its own bin."""
    if values.nunique(dropna=True) <= bins:
        return values.fillna(-1).astype(int).to_numpy()
    binned = pd.qcut(values, q=bins, labels=False, duplicates="drop")
    return binned.fillna(-1).astype(int).to_numpy()


def explode_pitches(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (frame, sounding key), with pitch class and octave."""
    out = (df[df["notes_active"] > 0].explode("active_pitches")
           .dropna(subset=["active_pitches"]).reset_index(drop=True))
    out["pitch"] = out["active_pitches"].astype(int)
    out["pitch_class"] = out["pitch"] % 12
    out["octave"] = out["pitch"] // 12
    return out


def feature_nmi(df: pd.DataFrame, num_codebooks: int, bins: int = 8) -> pd.DataFrame:
    """Normalized mutual information between each codebook's tokens and each feature.

    Scalar features are computed on the frame table (one row per frame).
    Pitch features are computed on the exploded table, so frames with more
    held keys contribute more rows; read them as "given a sounding key".
    """
    pitched = explode_pitches(df)
    results = {}
    for q in range(num_codebooks):
        col = f"token_cb{q}"
        row = {f: normalized_mutual_info_score(df[col], _discretize(df[f], bins)) for f in SCALAR_FEATURES}
        row.update({f: normalized_mutual_info_score(pitched[col], pitched[f]) for f in PITCH_FEATURES})
        results[q] = row
    out = pd.DataFrame(results).T
    out.index.name = "codebook"
    return out


def shuffled_nmi_baseline(df: pd.DataFrame, codebook: int, feature: str, bins: int = 8,
                          repeats: int = 5, seed: int = 0) -> float:
    """NMI after permuting the tokens: the score expected from chance alone with this many tokens."""
    rng = np.random.default_rng(seed)
    labels = _discretize(df[feature], bins)
    tokens = df[f"token_cb{codebook}"].to_numpy()
    return float(np.mean([normalized_mutual_info_score(rng.permutation(tokens), labels)
                          for _ in range(repeats)]))


def usage_feature_correlation(df: pd.DataFrame, codebook: int, usage_counts: np.ndarray,
                              min_count: int = 3000) -> pd.DataFrame:
    """Spearman correlation, across frequently used tokens, between how often a token is
    used and the mean value of each feature when it is emitted."""
    col = f"token_cb{codebook}"
    per_token = df.groupby(col)[SCALAR_FEATURES].mean()
    per_token["usage"] = usage_counts[per_token.index]
    per_token = per_token[per_token["usage"] >= min_count]

    rows = []
    for f in SCALAR_FEATURES:
        valid = per_token[f].notna()
        r, p = spearmanr(per_token.loc[valid, "usage"], per_token.loc[valid, f])
        rows.append({"feature": f, "spearman_r": r, "p_value": p, "n_tokens": int(valid.sum())})
    return pd.DataFrame(rows).set_index("feature")
