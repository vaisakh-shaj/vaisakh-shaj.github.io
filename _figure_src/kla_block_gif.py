"""Rebuild the KLA block animation with a plain, professional style.

Four frames, each highlighting one mapping between the KLA layer and the
underlying linear-Gaussian SSM:
  0: transition a, q      1: emission k_t, sigma^v_t
  2: observation v_t      3: posterior over z_t
"""
import io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Circle, FancyArrowPatch
from PIL import Image

plt.rcParams.update({
    'font.family': 'Arial',
    'mathtext.fontset': 'stixsans',
    'font.size': 13,
})

W, H = 1080, 1150
INK = '#222222'
MUTED = '#666666'
BLUE = '#1f4e79'
BLUE_FILL = '#e3edf7'
ORANGE = '#b8692b'
ORANGE_FILL = '#fbe9d7'
GREEN = '#3a7d1e'
GREEN_FILL = '#e6f1df'
OUT = '#c75b1c'
HL = '#d32f2f'          # highlight colour

TITLE = 'Kalman Filter Inference: Computation Graph / Architecture'
SUBTITLE = '(Connections to Bayesian Inference in a Markovian SSM)'


def arrow(ax, x0, y0, x1, y1, color, lw=1.6, style='-|>', ms=14, ls='-', conn=None):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=ms,
                                 color=color, lw=lw, linestyle=ls,
                                 connectionstyle=conn or 'arc3', shrinkA=0, shrinkB=0))


def box(ax, x0, y0, x1, y1, edge, fill, lw=1.4, r=8):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle=f'round,pad=0,rounding_size={r}',
                                ec=edge, fc=fill, lw=lw))


def text(ax, x, y, s, size=13, color=INK, weight='normal', ha='center', va='center', style='normal'):
    ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, fontstyle=style)


def frame(k):
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis('off')
    hl = lambda on, base: HL if on else base
    lw = lambda on, base=1.4: 3.0 if on else base

    # ---- title
    text(ax, W / 2, 26, TITLE, size=19, weight='bold')
    text(ax, W / 2, 56, SUBTITLE, size=16, color=MUTED)

    # ---- outputs
    post = k == 3
    for x, name, sym in ((350, 'posterior mean', r'$\mu^{z}_{1:t}$'), (574, 'posterior variance', r'$\sigma^{z}_{1:t}$')):
        text(ax, x, 92, name, size=18, color=MUTED)
        text(ax, x, 124, sym, size=25, color=hl(post, OUT))
        arrow(ax, x, 200, x, 148, hl(post, OUT), lw=lw(post, 1.8))

    # ---- natural -> moment box
    box(ax, 93, 200, 765, 290, hl(post, BLUE), BLUE_FILL, lw=lw(post))
    text(ax, 429, 226, 'Natural-to-moment conversion', size=18, color=BLUE, weight='bold')
    text(ax, 429, 262, r'$\mu_t \;=\; \lambda_t^{-1}\,\eta_t, \qquad \sigma_t \;=\; \lambda_t^{-1}$', size=22)

    # ---- KF box
    arrow(ax, 429, 360, 429, 292, hl(post, BLUE), lw=lw(post, 1.8))
    text(ax, 450, 326, r'$(\lambda^{z}_{1:t}\,,\;\; \eta^{z}_{1:t})$', size=20, color=hl(post, BLUE), ha='left')
    box(ax, 93, 360, 765, 640, hl(post, BLUE), BLUE_FILL, lw=lw(post, 1.8))
    text(ax, 429, 398, 'Information-form Kalman filter', size=25, weight='bold')
    text(ax, 429, 432, 'parallel scan via Möbius transforms', size=21, color=MUTED)
    text(ax, 429, 528, r'$\lambda_t \;=\; \lambda_t^{-} \;+\; k_t^{2}\,(\sigma^{v}_t)^{-1}$', size=24)
    text(ax, 429, 580, r'$\eta_t \;=\; \eta_t^{-} \;+\; k_t\,(\sigma^{v}_t)^{-1}\,v_t$', size=24)

    # ---- time-invariant (learned) parameters -> OU discretisation -> (a-bar, p-bar) into the filter
    dyn = k == 0
    text(ax, 917, 350, 'Time-invariant parameters', size=16, color=GREEN, weight='bold')
    text(ax, 917, 372, '(learned, diagonal)', size=16, color=GREEN)
    for i, (sym, lab) in enumerate(((r'$a$', 'decay rate'), (r'$p$', 'process noise'), (r'$\Delta t$', 'step size'))):
        y0 = 388 + i * 52
        box(ax, 795, y0, 1040, y0 + 46, hl(dyn, GREEN), GREEN_FILL, lw=lw(dyn))
        text(ax, 838, y0 + 23, sym, size=24)
        text(ax, 950, y0 + 23, lab, size=17, color=MUTED)
    arrow(ax, 917, 540, 917, 560, hl(dyn, GREEN), lw=lw(dyn, 1.8), ms=12)
    box(ax, 795, 560, 1040, 624, hl(dyn, GREEN), '#ffffff', lw=lw(dyn, 1.6))
    text(ax, 917, 578, 'OU discretisation', size=15, color=GREEN, weight='bold')
    text(ax, 917, 605, r'$\to\ \bar{a},\ \bar{p}$', size=20, color=hl(dyn, INK))
    arrow(ax, 795, 592, 767, 592, hl(dyn, GREEN), lw=lw(dyn, 1.8), ms=12)

    # ---- encoders (time-variant)
    obs = k == 1; val = k == 2
    encs = ((208, 'Feature\nextractor', r'$v_{1:t}$', 'values', val),
            (429, 'Noise\nestimator', r'$\sigma^{v}_{1:t}$', 'obs. variance', obs),
            (649, 'Obs. map\nestimator', r'$k_{1:t}$', 'obs. map', obs))
    for x, name, sym, lab, on in encs:
        arrow(ax, x, 770, x, 642, hl(on, ORANGE), lw=lw(on, 1.6))
        text(ax, x + 32, 680, sym, size=25, color=hl(on, ORANGE), ha='left')
        text(ax, x + 32, 716, lab, size=18, color=MUTED, ha='left')
        ax.add_patch(Polygon([(x - 105, 770), (x + 105, 770), (x + 42, 920), (x - 42, 920)],
                             closed=True, ec=hl(on, ORANGE), fc=ORANGE_FILL, lw=lw(on)))
        text(ax, x, 840, name, size=20)
    text(ax, 318, 962, 'Time-variant\n(per token)', size=17, color=ORANGE, weight='bold')

    # ---- token embeddings bus
    ax.plot([429, 429], [1095, 1005], color=INK, lw=2.4)
    ax.plot([208, 649], [1005, 1005], color=INK, lw=2.4)
    for x in (208, 429, 649):
        arrow(ax, x, 1005, x, 922, INK, lw=2.0)
    text(ax, 452, 1082, r'$u_{1:t}$', size=26, ha='left')
    text(ax, 452, 1114, 'token embeddings', size=18, color=MUTED, ha='left')

    # ---- underlying SSM inset
    zx = (792, 875, 957); zy, vy, r = 883, 1020, 27
    text(ax, 875, 1078, 'Underlying linear-Gaussian SSM', size=18, color=MUTED)
    for i in range(2):
        arrow(ax, zx[i] + r, zy, zx[i + 1] - r, zy, hl(dyn, '#444444'), lw=lw(dyn, 1.4), ms=12)
    text(ax, 833, 846, r'$\bar{a},\ \bar{p}$', size=19, color=hl(dyn, INK))
    for x in zx:
        arrow(ax, x, zy + r, x, vy - r, hl(obs, '#444444'), lw=lw(obs, 1.4), ms=12)
        arrow(ax, x + 4, vy - r, x + 6, zy + r, hl(post, BLUE), lw=lw(post, 1.2), ms=10, ls='--',
              conn='arc3,rad=0.45')
    text(ax, 902, 935, r'$k_t$', size=19, color=hl(obs, INK), ha='left')
    text(ax, 902, 970, r'$\sigma^{v}_t$', size=19, color=hl(obs, INK), ha='left')
    for x, lab in zip(zx, (r'$z_{t-1}$', r'$z_t$', r'$z_{t+1}$')):
        ax.add_patch(Circle((x, zy), r, ec=hl(post, '#444444'), fc='white', lw=lw(post, 1.3)))
        text(ax, x, zy, lab, size=16)
    for x, lab in zip(zx, (r'$v_{t-1}$', r'$v_t$', r'$v_{t+1}$')):
        ax.add_patch(Circle((x, vy), r, ec=hl(val, '#444444'), fc='#dcdcdc', lw=lw(val, 1.3)))
        text(ax, x, vy, lab, size=16)

    buf = io.BytesIO(); fig.savefig(buf, format='png', facecolor='white'); plt.close(fig)
    buf.seek(0); return Image.open(buf).convert('RGB')


if __name__ == '__main__':
    import sys
    out_dir = sys.argv[1]
    frames = [frame(k) for k in range(4)]
    for k, f in enumerate(frames):
        f.save(f'{out_dir}/new_f{k}.png')
    frames[3].save(f'{out_dir}/kla_architecture_static.png')
    pal = [f.convert('P', palette=Image.ADAPTIVE, colors=128) for f in frames]
    pal[0].save(f'{out_dir}/kla_architecture.gif', save_all=True, append_images=pal[1:],
                duration=2500, loop=0, optimize=True)
    print('ok', frames[0].size)
