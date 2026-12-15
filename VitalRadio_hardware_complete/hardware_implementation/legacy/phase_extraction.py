"""Extract slow-time phase from one fixed range bin and receive channel."""
import numpy as np
from scipy.signal import detrend
from radar_config import C


def chest_phase(z, k, rx, cfg):
    trace = z[:, k, rx]
    if np.max(abs(trace)) == 0:
        raise ValueError('Selected range bin is empty.')
    phase = detrend(np.unwrap(np.angle(trace)))
    fc = (cfg['fStrt'] + cfg['fStop'])/2
    displacement_mm = 1000 * C/(4*np.pi*fc) * phase
    return phase, displacement_mm
