import numpy as np
import pandas as pd
import corner

import matplotlib.pyplot as plt
from matplotlib import rc, rcParams
from cycler import cycler
my_colors = ['navy', 'coral', 'c', 'crimson', 'springgreen', 'gold',
             'dodgerblue', 'hotpink', 'forestgreen', 'moccasin', 'darkred', 'teal']
rc_params = {'axes.labelsize': 14,
             'axes.titlesize': 14,
             'legend.fontsize': 14,
             'xtick.labelsize': 12,
             'ytick.labelsize': 12,
             'text.usetex' : True,
             'text.latex.preamble' : '\\usepackage{txfonts}',
             'font.size': 14,
             'font.family': 'serif',
             'font.serif': 'times',
             'mathtext.default': 'sf',
             'lines.markeredgewidth' : 1,
             'lines.linewidth' : 2,
             'axes.prop_cycle' : cycler(color=my_colors),
            }
rcParams.update(rc_params)

Du = pd.read_feather('../test_data/O4_MD_SDSS_SIE_unlensed.feather')
Dl = pd.read_feather('../test_data/O4_MD_SDSS_SIE_lensed_pairs.feather')

keys = ['log10_chirp_mass', 'log10_mass_ratio', 'chi_eff']
latex_labels = [r'$\log_{10} \mathcal{M}$', r'$\log_{10} q$', r'$\chi_{\rm eff}$']

fig = plt.figure(figsize=(6,6))
corner.corner(Du[keys], labels=latex_labels, color='navy', label='Unlensed', plot_datapoints=False, plot_contours=True, plot_density=False, fill_contours=True, levels=(0.393, 0.864, 0.989), smooth=0.5, show_titles=True, hist_kwargs={"density": True}, fig=fig)
corner.corner(Dl[keys], labels=latex_labels, color='coral', label='Lensed', plot_datapoints=False, plot_contours=True, plot_density=False, fill_contours=True, levels=(0.393, 0.864, 0.989), smooth=0.5, show_titles=True, hist_kwargs={"density": True}, fig=fig)
axes = np.array(fig.axes).reshape((len(keys), len(keys)))
axes[0,1].scatter([], [], color='navy', label='Unlensed')
axes[0,1].scatter([], [], color='coral', label='Lensed')
axes[0,1].legend(loc='upper right')
plt.savefig('../paper/fig/O4_MD_SDSS_SIE_corner.jpg', dpi=200, bbox_inches='tight')
plt.close(fig)