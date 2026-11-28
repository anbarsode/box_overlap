"""Plot the O4 intrinsic prior samples. Run as a module from the project root."""
import argparse
import os
from pathlib import Path

for setting in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(setting, '1')

import numpy as np

from bo.priors import PARAMS, read_samples
from validation.plot_style import CORNER_SETTINGS, plot_style


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('test_data'))
    parser.add_argument('--output', type=Path,
                        default=Path('paper/fig/O4_MD_SDSS_SIE_corner.jpg'))
    args = parser.parse_args()

    import corner

    plt = plot_style()
    fig = plt.figure(figsize=(6, 6))
    labels = [r'$\log_{10}\mathcal{M}$', r'$\log_{10}q$', r'$\chi_{\rm eff}$']
    populations = ('unlensed', 'lensed_pairs')
    fields = [read_samples(args.data / f'O4_MD_SDSS_SIE_{name}.feather', PARAMS[:3])
              for name in populations]
    lower = np.minimum(*(samples.min(axis=0) for samples in fields))
    upper = np.maximum(*(samples.max(axis=0) for samples in fields))
    limits = list(zip(lower, upper))
    for samples, color, label in zip(fields, ('navy', 'coral'), ('Unlensed', 'Lensed')):
        corner.corner(samples, labels=labels, color=color, range=limits, fig=fig,
                      **CORNER_SETTINGS)
        fig.axes[1].scatter([], [], color=color, label=label)

    fig.axes[1].legend(loc='upper right')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
