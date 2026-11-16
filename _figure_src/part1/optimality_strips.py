"""Part 1 figure: when is the posterior mean E[z_t | o_{1:t}] the optimum of the estimation problem (A)?

Redrawn (2026-11-14) to match the originally published figure, with the series notation z_t / o_t.
Output: assets/img/kla_part1/optimality_strips.png (1091 x 1056 px at 180 dpi).
"""
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

out = sys.argv[1] if len(sys.argv) > 1 else 'optimality_strips.png'

BLUE_FILL, BLUE_EDGE, BLUE_TXT = '#cce0f0', '#a9cbe6', '#1f5f9e'
ORNG_FILL, ORNG_EDGE, ORNG_TXT = '#f9dfc0', '#f3c79a', '#c46a00'
BOTH_FILL = '#d8ccb7'
XDIV, YDIV = 0.548, 0.31

fig, ax = plt.subplots(figsize=(6.06, 5.87), dpi=180)
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.set_facecolor('#f9f9f9')
for side in ('top', 'right'):
    ax.spines[side].set_visible(False)

# dividers
ax.axvline(XDIV, color='#bbbbbb', lw=0.8, ls='--', zorder=1)
ax.axhline(YDIV, color='#bbbbbb', lw=0.8, ls='--', zorder=1)

# Thm 1-a strip: MSE row, all distributions (left part shown in blue)
ax.add_patch(Rectangle((0.018, 0.018), XDIV - 0.018, YDIV - 0.018, fc=BLUE_FILL, ec=BLUE_EDGE, lw=1.5, zorder=2))
# Thm 1 strip: symmetric & unimodal column, all reasonable losses
ax.add_patch(Rectangle((XDIV, 0.018), 0.979 - XDIV, 0.98 - 0.018, fc=ORNG_FILL, ec=ORNG_EDGE, lw=1.5, zorder=2))
# overlap: Gaussian / LGSSM
ax.add_patch(Rectangle((XDIV, 0.018), 0.979 - XDIV, YDIV - 0.018, fc=BOTH_FILL, ec='#222222', lw=2.4, zorder=3))

ax.text(0.765, 0.86, 'Thm 1', ha='center', va='center', fontsize=10.5, fontweight='bold', color=ORNG_TXT, zorder=4)
ax.text(0.765, 0.815, 'all-loss optimal', ha='center', va='center', fontsize=10.5, color=ORNG_TXT, zorder=4)
ax.text(0.07, 0.20, 'Thm 1–a', ha='left', va='center', fontsize=10.5, fontweight='bold', color=BLUE_TXT, zorder=4)
ax.text(0.07, 0.155, 'MSE-optimal', ha='left', va='center', fontsize=10.5, color=BLUE_TXT, zorder=4)
ax.plot([0.695], [0.165], marker='*', markersize=17, markerfacecolor='#f7d02c', markeredgecolor='black',
        markeredgewidth=1.0, zorder=5)
ax.text(0.745, 0.165, 'Gaussian\n(LGSSM)', ha='left', va='center', fontsize=9.5, fontweight='bold',
        color='black', linespacing=1.15, zorder=5)
ax.text(0.07, 0.84,
        'no theorem-guaranteed\noptimality of $\\mathbb{E}[z_t \\mid o_{1:t}]$\n(asymmetric / multimodal\n × non-MSE loss)',
        ha='left', va='top', fontsize=8.6, fontstyle='italic', color='#888888', linespacing=1.35, zorder=4)

ax.set_xticks([0.284, 0.764])
ax.set_xticklabels(['asymmetric /\nmultimodal', 'symmetric &\nunimodal'], fontsize=9.5)
ax.set_yticks([0.163, 0.64])
ax.set_yticklabels(['MSE ($\\epsilon^2$)', 'reasonable\nlosses'], fontsize=9.5)
ax.set_xlabel('distribution class $\\mathcal{D}$', fontsize=11, labelpad=8)
ax.set_ylabel('loss class $\\mathcal{L}$', fontsize=11, labelpad=8)
ax.set_title('When is $\\mathbb{E}[z_t \\mid o_{1:t}]$ the optimum of (A)?', fontsize=14, fontweight='bold', pad=12)

fig.savefig(out, dpi=180, facecolor='white', bbox_inches='tight', pad_inches=0.08)
print('saved', out)
