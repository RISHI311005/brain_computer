"""
utils/metrics.py
Compute SNR, ITR, and Compression Ratio for EEG channel selection evaluation.
"""
import numpy as np


def compute_snr(signal: np.ndarray, noise_band: tuple = (0.5, 7.0),
                signal_band: tuple = (8.0, 30.0), fs: int = 512) -> float:
    """
    Compute Signal-to-Noise Ratio in dB using power spectral density.

    Args:
        signal: 1-D numpy array (samples,)
        noise_band: (low, high) Hz for noise estimation
        signal_band: (low, high) Hz for signal estimation (mu + beta)
        fs: Sampling frequency in Hz

    Returns:
        SNR in dB (float)
    """
    from scipy.signal import welch

    freqs, psd = welch(signal, fs=fs, nperseg=min(256, len(signal)))

    def band_power(f_low, f_high):
        idx = np.logical_and(freqs >= f_low, freqs <= f_high)
        trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
        return trapz(psd[idx], freqs[idx])

    sig_pow = band_power(*signal_band)
    noi_pow = band_power(*noise_band)

    if noi_pow == 0:
        return float('inf')
    return 10 * np.log10(sig_pow / noi_pow)


def compute_snr_per_channel(data: np.ndarray, fs: int = 512) -> np.ndarray:
    """
    Compute SNR for each channel.

    Args:
        data: (channels, samples) array
        fs: Sampling frequency

    Returns:
        snr_values: (channels,) array of SNR in dB
    """
    snr_values = []
    for ch in range(data.shape[0]):
        snr_values.append(compute_snr(data[ch], fs=fs))
    return np.array(snr_values)


def compute_itr(N: int, P: float, T: float) -> float:
    """
    Compute Information Transfer Rate (bits/min).

    Formula: ITR = (log2(N) + P*log2(P) + (1-P)*log2((1-P)/(N-1))) * 60/T

    Args:
        N: Number of classes
        P: Classification accuracy (0–1)
        T: Trial duration in seconds

    Returns:
        ITR in bits/min
    """
    if P <= 0 or P > 1 or N < 2 or T <= 0:
        return 0.0

    if P == 1.0:
        bit_rate = np.log2(N)
    elif P < 1.0 / N:
        bit_rate = 0.0
    else:
        bit_rate = (np.log2(N)
                    + P * np.log2(P)
                    + (1 - P) * np.log2((1 - P) / (N - 1)))

    itr = bit_rate * (60.0 / T)
    return max(0.0, itr)


def compute_compression_ratio(original_channels: int,
                               selected_channels: int) -> dict:
    """
    Compute dimensionality compression ratio.

    Args:
        original_channels: Total number of EEG channels
        selected_channels: Number of selected channels

    Returns:
        dict with 'ratio', 'original', 'selected', 'label'
    """
    if selected_channels == 0:
        ratio = float('inf')
    else:
        ratio = original_channels / selected_channels

    return {
        "original": original_channels,
        "selected": selected_channels,
        "ratio": round(ratio, 2),
        "label": f"{original_channels} → {selected_channels} channels ({ratio:.1f}x)"
    }


def compute_all_metrics(data: np.ndarray, selected_indices: list,
                        accuracy: float = 0.80, n_classes: int = 2,
                        trial_duration: float = 4.0, fs: int = 512) -> dict:
    """
    Compute SNR, ITR, and Compression Ratio together.

    Args:
        data: (channels, samples) EEG data array
        selected_indices: list of selected channel indices
        accuracy: Classifier accuracy (default 0.80)
        n_classes: Number of MI classes (default 2)
        trial_duration: Duration of one trial in seconds
        fs: Sampling frequency

    Returns:
        dict with all three metrics
    """
    original_ch = data.shape[0]
    selected_ch = len(selected_indices)
    selected_data = data[selected_indices]

    snr_per_ch = compute_snr_per_channel(selected_data, fs=fs)
    mean_snr = float(np.mean(snr_per_ch))

    itr = compute_itr(n_classes, accuracy, trial_duration)
    cr = compute_compression_ratio(original_ch, selected_ch)

    return {
        "snr": {
            "mean_db": round(mean_snr, 2),
            "per_channel_db": [round(v, 2) for v in snr_per_ch.tolist()]
        },
        "itr": {
            "bits_per_min": round(itr, 2),
            "accuracy_used": accuracy,
            "n_classes": n_classes,
            "trial_duration_s": trial_duration
        },
        "compression_ratio": cr
    }
