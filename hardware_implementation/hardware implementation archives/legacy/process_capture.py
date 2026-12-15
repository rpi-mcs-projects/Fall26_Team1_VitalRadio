"""Run the single-person range/phase/vital-sign pipeline and save results."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from radar_config import frame_period
from range_processing import range_fft, select_target
from phase_extraction import chest_phase
from vital_sign_estimation import estimate_band


def timing_check(raw, host, fs):
    # Signed int16 wire counters interpreted modulo 2^16. The expected
    # increment is firmware dependent; infer it provisionally and report it.
    ctr = raw[:, 0, 0].astype(np.int64) % 65536
    delta = np.diff(ctr) % 65536
    values, counts = np.unique(delta, return_counts=True)
    step = int(values[np.argmax(counts)])
    bad = int(np.count_nonzero(delta != step))
    host_fs = (len(host)-1)/(host[-1]-host[0]) if host[-1] > host[0] else 0
    print(f'Counter increment (observed): {step}; inconsistent intervals: {bad}; host receive rate: {host_fs:.2f} Hz')
    if step == 0 or bad or not np.all(np.diff(host)>0) or abs(host_fs/fs-1) > .15:
        raise ValueError('Timing inconsistent. Inspect counters and repeat capture before estimating BPM.')
    return step, host_fs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('capture', type=Path)
    p.add_argument('--range-min', type=float, default=1.0)
    p.add_argument('--range-max', type=float, default=2.5)
    p.add_argument('--output-dir', type=Path, required=True)
    args = p.parse_args()
    if not 0 <= args.range_min < args.range_max:
        p.error('Invalid range window.')
    with np.load(args.capture, allow_pickle=False) as d:
        raw, host = d['raw'], d['host_time_s']
        cfg, adc_fs, source = json.loads(str(d['config_json'])), float(d['adc_fs_hz']), str(d['source'])
    fs = 1/frame_period(cfg)
    if len(raw) < 2 or len(host) != len(raw):
        raise ValueError('Incomplete recording.')
    step, host_fs = timing_check(raw, host, fs)
    ranges, z = range_fft(raw, cfg, adc_fs)
    k, rx, power = select_target(ranges, z, args.range_min, args.range_max)
    phase, disp = chest_phase(z, k, rx, cfg)
    breathing, br, f, brmag = estimate_band(phase, fs, (.1,.5))
    heart, hr, _, hrmag = estimate_band(phase, fs, (.8,2.5))
    harmonic = round(heart/breathing)
    harmonic_warning = harmonic >= 2 and abs(heart-harmonic*breathing) <= 60*fs/len(phase)
    result = dict(source=source, frames=len(raw), nominal_fs_hz=fs,
                  host_receive_rate_hz=host_fs, observed_counter_increment=step,
                  range_m=float(ranges[k]), rx_channel=rx+1,
                  breathing_bpm=breathing, heart_candidate_bpm=heart,
                  possible_breathing_harmonic=bool(harmonic_warning))
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    (out/'results.json').write_text(json.dumps(result, indent=2))
    t = np.arange(len(raw))/fs
    fig, axes = plt.subplots(4, 1, figsize=(10, 11), constrained_layout=True)
    axes[0].plot(ranges, 10*np.log10(np.maximum(power, 1e-20)))
    axes[0].axvline(ranges[k], linestyle='--'); axes[0].set_xlim(0, max(5,args.range_max))
    axes[0].set(xlabel='Range (m)', ylabel='Power (dB, relative)', title='Mean range profile')
    axes[1].plot(t, disp); axes[1].set(xlabel='Time (s)', ylabel='Displacement (mm)', title='Phase-derived relative motion')
    axes[2].plot(t, br, label='Breathing band'); axes[2].plot(t, hr, label='Heart band'); axes[2].legend(); axes[2].set(xlabel='Time (s)', ylabel='Phase (rad)')
    axes[3].plot(f, brmag/max(brmag), label='Breathing'); axes[3].plot(f, hrmag/max(hrmag), label='Heart candidate'); axes[3].set(xlim=(0,3), xlabel='Frequency (Hz)', ylabel='Normalized magnitude'); axes[3].legend()
    fig.suptitle(f'{source.upper()} | breathing {breathing:.1f} bpm | heart candidate {heart:.1f} bpm')
    fig.savefig(out/'vital_signs.png', dpi=150); plt.close(fig)
    print(json.dumps(result, indent=2))
    if harmonic_warning:
        print('WARNING: Heart-band peak may be a breathing harmonic.')
    print('Candidate estimates only; validate against independent reference. Nominal timing must be verified on hardware.')


if __name__ == '__main__':
    main()
