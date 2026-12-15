"""Capture single-Tx real IF data or generate explicitly synthetic test data."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from radar_config import C, ADC_FS, radar_config, frame_period, add_tool_argument, open_board


def synthetic(cfg, count):
    rng = np.random.default_rng(42)
    t = np.arange(count) * frame_period(cfg)
    fast = np.arange(1, cfg['N']) / ADC_FS
    fc = (cfg['fStrt'] + cfg['fStop']) / 2
    slope = (cfg['fStop'] - cfg['fStrt']) / cfg['TRampUp']
    displacement = .003 * np.sin(2*np.pi*.25*t) + .0002 * np.sin(2*np.pi*1.2*t)
    r = 1.8 + displacement
    phase = 2*np.pi * (2*slope*r[:, None]*fast[None, :]/C + 2*fc*displacement[:, None]/C)
    offsets = np.array([0, .3, -.4, .6])
    signal = 5000*np.cos(phase[:, :, None] + offsets)
    signal += 120*rng.standard_normal(signal.shape)
    frames = np.zeros((count, cfg['N'], 4), dtype=np.int16)
    frames[:, 0, :] = (np.arange(count) % 65536).astype(np.uint16).view(np.int16)[:, None]
    frames[:, 1:, :] = np.rint(signal).astype(np.int16)
    return frames, t


def capture(tool, cfg, count):
    board = open_board(tool)
    frames, times = [], []
    try:
        board.BrdRst()
        board.RfRxEna()
        board.RfTxEna(1, 100)
        board.RfMeas(cfg)
        start = time.perf_counter()
        for i in range(count):
            # Device PWM controls acquisition timing; do not insert sleep here.
            data = np.asarray(board.BrdGetData())
            received = time.perf_counter() - start
            if data.shape != (cfg['N'], 4):
                raise RuntimeError(f'Unexpected frame shape: {data.shape}')
            frames.append(data.copy())
            times.append(received)
            if (i+1) % 100 == 0:
                print(f'Captured {i+1}/{count} frames', flush=True)
    finally:
        try:
            board.BrdRst()
        except Exception as e:
            print(f'Radar reset failed: {e}. Disconnect USB after exiting.')
    return np.asarray(frames), np.asarray(times)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_tool_argument(p)
    p.add_argument('--seconds', type=float, default=60)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--synthetic', action='store_true')
    args = p.parse_args()
    if args.output.suffix.lower() != '.npz':
        p.error('--output must end with .npz')
    if args.output.exists():
        p.error('Output already exists; choose a new filename.')
    cfg = radar_config()
    count = round(args.seconds / frame_period(cfg))
    if not 2 <= count <= 12000:
        p.error('Choose a duration between 0.1 and 600 seconds.')
    frames, times = synthetic(cfg, count) if args.synthetic else capture(args.tool, cfg, count)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, raw=frames, host_time_s=times,
                        config_json=json.dumps(cfg), adc_fs_hz=ADC_FS,
                        source='synthetic' if args.synthetic else 'hardware')
    print(f'Saved {args.output}: {frames.shape}, source={"synthetic" if args.synthetic else "hardware"}')


if __name__ == '__main__':
    main()
