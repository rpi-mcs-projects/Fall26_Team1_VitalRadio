"""Single-transmitter TinyRad configuration (SI units)."""
from pathlib import Path
import argparse
import sys

C = 299_792_458.0
ADC_FS = 1e6
DEFAULT_TOOL = Path(r'D:\Fall 2026\Modern Communcation Systems\tinypod\TinyRadTool')


def radar_config():
    # The TinyRadTool API uses FrmMeasSiz (not FrmSizMeas in the manual).
    return dict(fStrt=24e9, fStop=24.25e9, TRampUp=256e-6,
                N=256, Perd=1e-3, Seq=[1], CycSiz=4,
                FrmSiz=50, FrmMeasSiz=1)


def frame_period(cfg):
    return len(cfg['Seq']) * cfg['FrmSiz'] * cfg['Perd']


def add_tool_argument(parser):
    parser.add_argument('--tool', type=Path, default=DEFAULT_TOOL,
                        help='Path to the existing TinyRadTool clone')


def open_board(tool):
    import usb.core
    import usb.backend.libusb1
    if usb.backend.libusb1.get_backend() is None:
        raise RuntimeError('libusb backend not found; use the configured TinyRadTool venv.')
    if usb.core.find(idVendor=0x064B, idProduct=0x7823) is None:
        raise RuntimeError('TinyRad not detected. Connect radar and check its Windows driver.')
    root = tool.resolve()
    if not (root / 'src/cmd_modules/TinyRad.py').is_file():
        raise FileNotFoundError(f'TinyRadTool source not found in {root}; use --tool.')
    sys.path.insert(0, str(root))
    from src.cmd_modules.TinyRad import TinyRad
    return TinyRad()
