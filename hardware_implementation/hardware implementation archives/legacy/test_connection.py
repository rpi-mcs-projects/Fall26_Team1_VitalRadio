"""Check USB communication and firmware without configuring RF measurements."""
import argparse
from radar_config import add_tool_argument, open_board


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_tool_argument(parser)
    args = parser.parse_args()
    board = open_board(args.tool)
    version = board.BrdGetSwVers()
    print('Board firmware:', version)
    if version['SwMaj'] < 0:
        raise RuntimeError('Device detected but firmware query failed.')
    print('Board command communication verified.')


if __name__ == '__main__':
    main()
