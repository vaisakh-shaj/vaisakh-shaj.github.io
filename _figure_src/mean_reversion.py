import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

rng = np.random.default_rng(11)
T, dt, sigma, theta, mu = 400, 0.05, 1.0, 1.2, 0.0
t = np.arange(T) * dt

def simulate(th, z0):
    z = np.empty(T); z[0] = z0
    for k in range(1, T):
        z[k] = z[k-1] - th * (z[k-1] - mu) * dt + sigma * np.sqrt(dt) * rng.standard_normal()
    return z

RED, GREEN, INK, MUTED = '#d32f2f', '#2e7d32', '#222222', '#6b6b6b'
YMAX = 8
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12, 'axes.edgecolor': '#bdbdbd',
                     'axes.linewidth': 0.8, 'xtick.color': MUTED, 'ytick.color': MUTED})
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)

# Left: random walk - uncertainty grows like sqrt(t), paths wander off
ax = axes[0]
band = 2 * sigma * np.sqrt(t)
ax.fill_between(t, -band, band, color=RED, alpha=0.10, lw=0)
for _ in range(3):
    ax.plot(t, simulate(0.0, 0.0), color=RED, lw=1.6, alpha=0.9)
ax.set_title('No mean reversion: uncertainty keeps growing', color=INK, fontsize=13, loc='left')

# Right: OU - paths from far away are pulled back to mu, variance settles at sigma^2 / (2 theta)
ax = axes[1]
s_inf = sigma / np.sqrt(2 * theta)
ax.fill_between(t, mu - 2 * s_inf, mu + 2 * s_inf, color=GREEN, alpha=0.10, lw=0)
ax.axhline(mu, color=MUTED, lw=1, ls='--')
for z0 in (-5.0, 0.5, 5.0):
    ax.plot(t, simulate(theta, z0), color=GREEN, lw=1.6, alpha=0.9)
ax.annotate(r'$m$', xy=(1.01, (mu + YMAX) / (2 * YMAX)), xycoords='axes fraction',
            color=MUTED, fontsize=14, va='center')
ax.set_title(r'OU prior: pulled back to $m$, uncertainty settles', color=INK, fontsize=13, loc='left')

for ax in axes:
    ax.set_ylim(-YMAX, YMAX); ax.set_xlim(0, t[-1])
    ax.set_xticks([]); ax.set_xlabel('time (tokens)  \u2192', color=MUTED)
    ax.grid(axis='y', color='#eeeeee', lw=0.8); ax.set_axisbelow(True)
    for side in ('top', 'right'): ax.spines[side].set_visible(False)
axes[0].set_ylabel('latent state $z$', color=MUTED)
fig.tight_layout(w_pad=3)
fig.savefig(r'C:/Users/vaisa/source/repos/vaisakh-shaj.github.io/assets/img/kla_part2/mean_reversion_v2.png',
            dpi=160, facecolor='white')
