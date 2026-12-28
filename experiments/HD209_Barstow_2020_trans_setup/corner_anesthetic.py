#!/usr/bin/env python3
"""Corner plot from nested_samples.csv, with anesthetic."""

from anesthetic import read_chains
import matplotlib.pyplot as plt
import seaborn as sns

# Colours
sns.set_palette("colorblind")
colors = sns.color_palette("colorblind")

# Nested samples
samples = read_chains("nested_samples.csv")

# Parameters to plot
params = ['R_p', 'T_iso', 'log_10_f_H2O']

# Plot types
kinds = {
    'diagonal': 'kde_1d',  # 1D KDE
    'lower': 'kde_2d',  # contours
}

# Contours
axes = samples.plot_2d(params, kinds=kinds, color=colors[0])

# Scatter points
samples.plot_2d(axes, kinds={'lower': 'scatter_2d'}, alpha=0.3, color=colors[0])

# Quantiles on the diagonal
quantiles = [0.16, 0.5, 0.84]
for i, param in enumerate(params):
    ax_diag = axes[param][param]

    # Quantiles
    param_quantiles = samples[param].quantile(quantiles)
    q16, q50, q84 = param_quantiles

    ymin, ymax = ax_diag.get_ylim()

    # Vertical lines
    for q, qval in zip(quantiles, param_quantiles):
        linestyle = '--' if q == 0.5 else ':'  # dashed for the median
        ax_diag.axvline(qval, color=colors[0], linestyle=linestyle, linewidth=1.5, alpha=0.7)

    # Median and uncertainties
    upper = q84 - q50
    lower = q50 - q16
    label_text = f"${q50:.3f}^{{+{upper:.3f}}}_{{-{lower:.3f}}}$"

    ax_diag.text(0.5, 1.05, label_text,
                 transform=ax_diag.transAxes,
                 fontsize=9,
                 verticalalignment='bottom',
                 horizontalalignment='center')

fig = axes.figure if hasattr(axes, 'figure') else plt.gcf()

# Style
fig.suptitle('Posterior Corner Plot', y=0.995, fontsize=14)
plt.tight_layout()

# Save
plt.savefig('corner_plot.png', dpi=300, bbox_inches='tight')
plt.savefig('corner_plot.pdf', bbox_inches='tight')
print("[corner] Saved corner_plot.png and corner_plot.pdf")

plt.show()
