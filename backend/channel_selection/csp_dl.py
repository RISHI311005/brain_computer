"""
channel_selection/csp_dl.py
CSP (Common Spatial Patterns) and shallow ConvNet-based EEG channel selection.
"""
import numpy as np
from backend.utils.metrics import compute_all_metrics


def apply_csp(data: np.ndarray, labels: np.ndarray,
              n_components: int = 4) -> tuple:
    """
    Compute CSP spatial filters for 2-class motor imagery.

    Args:
        data: (trials, channels, samples)
        labels: (trials,) binary class labels (0 or 1)
        n_components: number of CSP components per class (total = 2 * n_components)

    Returns:
        filters: (n_components_total, channels) — spatial filter matrix
        eigenvalues: corresponding eigenvalues
    """
    classes = np.unique(labels)
    if len(classes) != 2:
        raise ValueError("CSP requires exactly 2 classes.")

    cls1_data = data[labels == classes[0]]  # (n1, channels, samples)
    cls2_data = data[labels == classes[1]]  # (n2, channels, samples)

    def cov_mean(x):
        # Compute mean normalised covariance matrix
        covs = []
        for trial in x:
            c = np.dot(trial, trial.T) / trial.shape[1]
            covs.append(c / np.trace(c))
        return np.mean(covs, axis=0)

    Σ1 = cov_mean(cls1_data)
    Σ2 = cov_mean(cls2_data)
    Σ = Σ1 + Σ2

    # Whiten composite covariance
    eigvals_Σ, eigvecs_Σ = np.linalg.eigh(Σ)
    P = eigvecs_Σ @ np.diag(eigvals_Σ ** -0.5) @ eigvecs_Σ.T

    # Transform Σ1
    S1_tilde = P @ Σ1 @ P.T
    eigvals, eigvecs = np.linalg.eigh(S1_tilde)

    # Sort: first n_components largest, last n_components smallest
    order = np.argsort(eigvals)[::-1]
    idx = np.concatenate([order[:n_components], order[-n_components:]])
    selected_vecs = eigvecs[:, idx]

    # De-whiten to get filters in electrode space
    filters = selected_vecs.T @ P  # (2*n_components, channels)

    return filters, eigvals[idx]


def channel_importance_from_csp(filters: np.ndarray) -> np.ndarray:
    """
    Convert CSP filter matrix to per-channel importance scores.

    Args:
        filters: (n_filters, channels)

    Returns:
        importance: (channels,) — sum of squared filter weights per channel
    """
    return np.sum(filters ** 2, axis=0)


def select_channels_csp(data: np.ndarray, labels: np.ndarray,
                         n_select: int = 8, n_components: int = 4,
                         fs: int = 512) -> dict:
    """
    Select top-k channels using CSP spatial filter weights.

    Args:
        data: (trials, channels, samples)
        labels: (trials,) binary labels
        n_select: number of channels to select
        n_components: CSP components
        fs: sampling frequency

    Returns:
        dict with selected_channels, csp_weights, metrics
    """
    if data.ndim == 2:
        raise ValueError("CSP requires 3D data: (trials, channels, samples)")

    trials, channels, samples = data.shape

    filters, eigenvalues = apply_csp(data, labels, n_components=n_components)
    importances = channel_importance_from_csp(filters)  # (channels,)

    ranked = np.argsort(importances)[::-1]
    selected = ranked[:n_select].tolist()

    flat_data = data.reshape(channels, -1)
    metrics = compute_all_metrics(flat_data, selected, fs=fs)

    return {
        "method": "Embedded (CSP)",
        "selected_channels": selected,
        "channel_importances": importances.tolist(),
        "csp_filters": filters.tolist(),
        "eigenvalues": eigenvalues.tolist(),
        "top_channels": ranked[:n_select].tolist(),
        "metrics": metrics
    }
