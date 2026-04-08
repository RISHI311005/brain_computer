"""
channel_selection/anova.py
ANOVA-based EEG channel selection pipeline.
"""
import numpy as np
from scipy.stats import f_oneway
from backend.utils.metrics import compute_all_metrics


def select_channels_anova(data: np.ndarray, labels: np.ndarray,
                           n_select: int = 8, fs: int = 512) -> dict:
    """
    Select top-k EEG channels by one-way ANOVA F-statistic across class labels.

    Args:
        data: (trials, channels, samples) or (channels, samples)
        labels: (trials,) class label array
        n_select: number of channels to select
        fs: sampling frequency

    Returns:
        dict with selected_channels, f_scores, p_values, metrics
    """
    if data.ndim == 3:
        trials, channels, samples = data.shape
        # Band-power features: mean squared per channel per trial
        feats = np.mean(data ** 2, axis=2)  # (trials, channels)
    elif data.ndim == 2:
        channels = data.shape[0]
        feats = data.T  # (samples, channels)
        labels = labels[:feats.shape[0]]
    else:
        raise ValueError("data must be 2D or 3D")

    unique_classes = np.unique(labels)
    f_scores = []
    p_values = []

    for ch_idx in range(feats.shape[1]):
        ch_feat = feats[:, ch_idx]
        groups = [ch_feat[labels == cls] for cls in unique_classes]
        groups = [g for g in groups if len(g) > 0]

        if len(groups) < 2:
            f_scores.append(0.0)
            p_values.append(1.0)
            continue

        try:
            f_stat, p_val = f_oneway(*groups)
        except Exception:
            f_stat, p_val = 0.0, 1.0

        f_scores.append(float(f_stat) if not np.isnan(f_stat) else 0.0)
        p_values.append(float(p_val) if not np.isnan(p_val) else 1.0)

    f_scores = np.array(f_scores)
    p_values = np.array(p_values)
    ranked = np.argsort(f_scores)[::-1]
    selected = ranked[:n_select].tolist()

    if data.ndim == 3:
        flat_data = data.reshape(channels, -1)
    else:
        flat_data = data

    metrics = compute_all_metrics(flat_data, selected, fs=fs)

    return {
        "method": "ANOVA-Based",
        "selected_channels": selected,
        "f_scores": f_scores.tolist(),
        "p_values": p_values.tolist(),
        "top_channels": ranked[:n_select].tolist(),
        "metrics": metrics
    }
