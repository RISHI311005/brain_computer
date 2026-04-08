"""
channel_selection/correlation.py
Correlation-based EEG channel selection pipeline.
"""
import numpy as np
from scipy.stats import pearsonr, spearmanr
from backend.utils.metrics import compute_all_metrics


def select_channels_correlation(data: np.ndarray, labels: np.ndarray,
                                 n_select: int = 8, method: str = "pearson",
                                 fs: int = 512) -> dict:
    """
    Select top-k EEG channels by correlation with class labels.

    Args:
        data: (channels, samples) or (trials, channels, samples)
        labels: class labels array (trials,) or (samples,)
        n_select: number of channels to select
        method: 'pearson' or 'spearman'
        fs: sampling frequency

    Returns:
        dict with selected_channels, scores, metrics
    """
    if data.ndim == 3:
        # (trials, channels, samples) -> compute per-trial mean, then average
        trials, channels, samples = data.shape
        # Use band power as feature per channel per trial
        feats = np.mean(data ** 2, axis=2)  # (trials, channels)
    elif data.ndim == 2:
        channels = data.shape[0]
        feats = data.T  # (samples, channels)
    else:
        raise ValueError("data must be 2D (channels, samples) or 3D (trials, channels, samples)")

    correlations = []
    corr_fn = pearsonr if method == "pearson" else spearmanr

    for ch_idx in range(feats.shape[1]):
        ch_feat = feats[:, ch_idx]
        lbl = labels[:len(ch_feat)]
        try:
            corr, _ = corr_fn(ch_feat, lbl)
        except Exception:
            corr = 0.0
        correlations.append(abs(float(corr)))

    correlations = np.array(correlations)
    ranked = np.argsort(correlations)[::-1]
    selected = ranked[:n_select].tolist()

    # Use full data for metric computation
    if data.ndim == 3:
        flat_data = data.reshape(channels, -1)
    else:
        flat_data = data

    metrics = compute_all_metrics(flat_data, selected, fs=fs)

    return {
        "method": f"Correlation ({method})",
        "selected_channels": selected,
        "channel_scores": correlations.tolist(),
        "top_channels": ranked[:n_select].tolist(),
        "metrics": metrics
    }
