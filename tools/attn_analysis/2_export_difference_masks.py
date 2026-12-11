"""Export candidate binary masks from saved difference maps."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import numpy as np
from tools.utils import export_masks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('outputs', nargs='+', type=Path)
    for output in parser.parse_args().outputs:
        geometry = (output / 'projection.npz').exists()
        with np.load(output / ('projection.npz' if geometry else 'aggregate.npz')) as data:
            export_masks(output, data['D'], data['M'], data['valid'] if geometry else None)
        print('Saved', output / 'masks_overview.png')


if __name__ == '__main__':
    main()
