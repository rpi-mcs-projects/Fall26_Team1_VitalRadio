"""Estimate candidate vital frequencies (not a medical measurement)."""
import numpy as np
from scipy.signal import butter, sosfiltfilt


def estimate_band(phase, fs, band):
    if len(phase)/fs < 30:
        raise ValueError('Use at least 30 seconds; 60 seconds is recommended.')
    if not 0 < band[0] < band[1] < fs/2:
        raise ValueError('Filter band must lie below Nyquist.')
    y = sosfiltfilt(butter(3, band, btype='bandpass', fs=fs, output='sos'), phase)
    freq = np.fft.rfftfreq(len(y), 1/fs)
    mag = abs(np.fft.rfft(y*np.hanning(len(y))))
    valid = np.flatnonzero((freq >= band[0]) & (freq <= band[1]))
    peak = valid[np.argmax(mag[valid])]
    if not np.isfinite(mag[peak]) or mag[peak] <= 1e-12:
        raise ValueError('No measurable spectral peak in band.')
    return float(60*freq[peak]), y, freq, mag
