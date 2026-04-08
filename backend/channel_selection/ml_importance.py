"""
channel_selection/ml_importance.py
Random Forest feature importance-based EEG channel selection pipeline.
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from backend.utils.metrics import compute_all_metrics


def extract_band_power_features(data: np.ndarray, fs: int = 512) -> np.ndarray:
    """
    Extract band-power features (delta, theta, mu, beta, gamma) per channel per trial.

    Args:
        data: (trials, channels, samples) or (channels, samples)
        fs: sampling frequency

    Returns:
        features: (trials, channels * n_bands) or (channels * n_bands,)
    """
    from scipy.signal import welch

    bands = {
        "delta": (1, 4),
        "theta": (4, 8),
        "mu":    (8, 13),
        "beta":  (13, 30),
        "gamma": (30, 45),
    }

    def _band_power_trial(trial_data):
        # trial_data: (channels, samples)
        feats = []
        for ch in range(trial_data.shape[0]):
            freqs, psd = welch(trial_data[ch], fs=fs,
                               nperseg=min(256, trial_data.shape[1]))
            for band_name, (lo, hi) in bands.items():
                idx = np.logical_and(freqs >= lo, freqs <= hi)
                trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
                feats.append(trapz(psd[idx], freqs[idx]))
        return feats

    if data.ndim == 3:
        features = [_band_power_trial(data[t]) for t in range(data.shape[0])]
        return np.array(features)
    elif data.ndim == 2:
        return np.array(_band_power_trial(data))
    else:
        raise ValueError("data must be 2D or 3D")


def select_channels_ml_importance(data: np.ndarray, labels: np.ndarray,
                                   n_select: int = 8, fs: int = 512,
                                   n_estimators: int = 200) -> dict:
    """
    Select top-k channels by Random Forest feature importance.

    Args:
        data: (trials, channels, samples)
        labels: (trials,) class label array
        n_select: number of channels to select
        fs: sampling frequency
        n_estimators: number of trees in the forest

    Returns:
        dict with selected_channels, importance scores, metrics
    """
    if data.ndim == 2:
        # single-trial mode: wrap in trial dimension
        data = data[np.newaxis, :, :]
        labels = np.array([labels[0]] if hasattr(labels, '__len__') else [0])

    trials, channels, samples = data.shape
    n_bands = 5

    features = extract_band_power_features(data, fs=fs)  # (trials, ch * bands)

    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    rf = RandomForestClassifier(n_estimators=n_estimators, random_state=42,
                                 n_jobs=-1)
    rf.fit(features_scaled, labels)

    importances = rf.feature_importances_  # (ch * bands,)
    # Aggregate importance per channel (sum over bands)
    ch_importances = importances.reshape(channels, n_bands).sum(axis=1)

    ranked = np.argsort(ch_importances)[::-1]
    selected = ranked[:n_select].tolist()

    flat_data = data.reshape(channels, -1)
    metrics = compute_all_metrics(flat_data, selected, fs=fs)

    return {
        "method": "ML Feature Importance",
        "selected_channels": selected,
        "channel_importances": ch_importances.tolist(),
        "top_channels": ranked[:n_select].tolist(),
        "metrics": metrics
    }
