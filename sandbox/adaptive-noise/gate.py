"""Routing from an observed waveform only. Requires mono float audio at 8 kHz."""
import numpy as np


def use_augmented(samples):
    """Switch for persistent frame energy. This is not a calibrated SNR estimate."""
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 1 or len(x) < 200 or not np.isfinite(x).all() or np.ptp(x) == 0:
        raise ValueError("Expected nonconstant finite mono audio, at least 25 ms at 8 kHz")
    x = x - x.mean()
    frames = np.lib.stride_tricks.sliding_window_view(x, 200)[::80]
    if len(frames) < 10:
        return False
    power = (frames * frames).mean(axis=1)
    return bool(np.quantile(power, 0.10, method="linear") >= 0.10 * power.mean())
