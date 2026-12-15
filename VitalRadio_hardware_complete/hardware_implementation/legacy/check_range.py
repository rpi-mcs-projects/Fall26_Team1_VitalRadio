"""Inspect a short reflector recording before attempting vital estimation."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from radar_config import frame_period
from range_processing import range_fft, select_target
from process_capture import timing_check


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('capture', type=Path)
    p.add_argument('--range-min', type=float, default=.8)
    p.add_argument('--range-max', type=float, default=4.0)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    with np.load(a.capture, allow_pickle=False) as d:
        raw, host = d['raw'], d['host_time_s']
        cfg, adc_fs, source = json.loads(str(d['config_json'])), float(d['adc_fs_hz']), str(d['source'])
    ranges, z = range_fft(raw, cfg, adc_fs)
    k, rx, power = select_target(ranges, z, a.range_min, a.range_max)
    print(f'{source}: {raw.shape}; strongest peak in selected range: {ranges[k]:.3f} m (Rx {rx+1})')
    try:
        timing_check(raw, host, 1/frame_period(cfg))
    except ValueError as e:
        print(f'WARNING: {e}')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    plt.plot(ranges, 10*np.log10(np.maximum(power, 1e-20)))
    plt.axvline(ranges[k], linestyle='--', label=f'Peak {ranges[k]:.2f} m')
    plt.xlim(0, max(5,a.range_max)); plt.xlabel('Range (m)'); plt.ylabel('Power (dB, relative)'); plt.title(f'{source}: range profile'); plt.legend(); plt.tight_layout()
    plt.savefig(a.output, dpi=150); plt.close()


if __name__ == '__main__':
    main()
