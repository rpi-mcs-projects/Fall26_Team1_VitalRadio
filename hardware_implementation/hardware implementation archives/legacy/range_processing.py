"""Complex range FFT from real IF samples; keep the phase."""
import numpy as np
from radar_config import C


def range_fft(raw, cfg, adc_fs, nfft=2048):
    if raw.ndim != 3 or raw.shape[1:] != (cfg['N'], 4):
        raise ValueError('Expected (frames, N, 4) for single-Tx capture.')
    # Vendor GUI removes row 0 (frame counter) before its FFT.
    x = raw[:, 1:, :].astype(float)
    x -= x.mean(axis=1, keepdims=True)
    w = np.hanning(x.shape[1])
    z = np.fft.rfft(x*w[None, :, None], n=nfft, axis=1) / w.sum()
    slope = (cfg['fStop']-cfg['fStrt']) / cfg['TRampUp']
    ranges = C*np.fft.rfftfreq(nfft, 1/adc_fs)/(2*slope)
    return ranges, z


def select_target(ranges, z, low, high):
    candidates = np.flatnonzero((ranges >= low) & (ranges <= high))
    if not len(candidates):
        raise ValueError('Empty target range window.')
    power = np.mean(abs(z)**2, axis=(0, 2))
    k = candidates[np.argmax(power[candidates])]
    # Avoid uncalibrated coherent combination of receive antennas.
    rx = int(np.argmax(np.mean(abs(z[:, k, :])**2, axis=0)))
    return int(k), rx, power
