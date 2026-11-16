"""Part 1 figure: unknown system + state observer schematic (animated).

A rotating globe (the unknown system) emits noisy observations o_t (a dot sliding down the red arrow);
the observer (eye) turns them into a state estimate z_hat_t plus uncertainty P_t.
Redrawn (2026-11-14) to match the originally published GIF, with the series notation z_t / o_t.
Output: assets/img/kla_part1/observer_figure.gif (640 x 1120 px, 30 frames, 160 ms each).
"""
import io
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Ellipse, Circle, FancyArrowPatch
from PIL import Image

out = sys.argv[1] if len(sys.argv) > 1 else 'observer_figure.gif'
W, H, N_FRAMES, MS = 640, 1120, 30, 160
NAVY, GLOBE = '#1f4e79', '#a9cde0'
RED, ORANGE = '#d83a3a', '#e07a3c'
BOX_SYS, BOX_OBS = '#efefef', '#fde2c4'


def frame(k):
    phase = k / N_FRAMES
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.set_aspect('equal'); ax.axis('off')
    T = lambda x, y, s, size, **kw: ax.text(x, y, s, fontsize=size, **kw)

    # ---------------- unknown system ----------------
    ax.add_patch(FancyBboxPatch((43, 43), 554, 420, boxstyle='round,pad=0,rounding_size=14',
                                fc=BOX_SYS, ec='black', lw=1.5))
    gx, gy, gr = 139, 145, 78
    ax.add_patch(Circle((gx, gy), gr, fc=GLOBE, ec=NAVY, lw=2))
    for j in range(4):                                   # rotating meridians
        a = (phase + j / 4) % 1.0
        w = abs(np.cos(np.pi * a)) * gr
        ax.add_patch(Ellipse((gx, gy), 2 * w, 2 * gr, fc='none', ec=NAVY, lw=1.0))
    ax.add_patch(Ellipse((gx, gy), 2 * gr, 32, fc='none', ec=NAVY, lw=1.0))
    T(242, 90, 'Unknown System', 18.5, ha='left', va='center', fontweight='bold')
    T(242, 168, '(stochastic) physical /\nblack-box world', 18, ha='left', va='center', fontstyle='italic',
      color='#666666', linespacing=1.15)
    T(320, 304, r'$z_{t+1} = f(z_t,\, u_t) + \omega_t$', 17.5, ha='center', va='center')
    T(320, 377, r'$o_t = g(z_t) + \gamma_t$', 17.5, ha='center', va='center')
    T(320, 436, r'state $z_t$ is hidden', 18.5, ha='center', va='center', fontweight='bold', color='#444444')

    # ---------------- observation arrow + travelling dot ----------------
    ax.add_patch(FancyArrowPatch((320, 463), (320, 562), arrowstyle='-|>', mutation_scale=28, color=RED, lw=5))
    T(350, 490, r'$o_t$', 19, ha='left', va='center', color=RED)
    T(350, 526, '(noisy obs)', 13, ha='left', va='center', fontstyle='italic', color=RED)
    dot_y = 463 + ((phase * 3) % 1.0) * 92
    ax.add_patch(Circle((320, dot_y), 7, fc=RED, ec='#7a1010', lw=1.2, zorder=5))

    # ---------------- observer ----------------
    ax.add_patch(FancyBboxPatch((43, 560), 554, 378, boxstyle='round,pad=0,rounding_size=14',
                                fc=BOX_OBS, ec='black', lw=1.5))
    ex, ey = 139, 686
    ax.add_patch(Ellipse((ex, ey), 102, 60, fc='white', ec=NAVY, lw=2))
    px = ex + 5 * np.sin(2 * np.pi * phase)              # pupil glances left/right
    ax.add_patch(Circle((px, ey), 24, fc='#6fa8d6', ec=NAVY, lw=1.6))
    ax.add_patch(Circle((px, ey), 9, fc='black'))
    ax.add_patch(Circle((px - 7, ey - 8), 3.2, fc='white'))
    T(242, 635, 'state observer /\nestimator', 19, ha='left', va='center', fontweight='bold', linespacing=1.1)
    T(242, 725, '(here: a Kalman filter)', 19, ha='left', va='center', fontstyle='italic', color='#666666')
    for x, s in ((170, r'$o_{1:t}$'), (247, r'$\mapsto$'), (320, r'$\hat{z}_t$'), (396, r'$+$'), (470, r'$P_t$')):
        T(x, 828, s, 19, ha='center', va='center')
    for x, s in ((170, 'noisy obs.\nsequence'), (320, 'estimate of\ntrue state'), (470, 'uncertainty\nestimate')):
        T(x, 890, s, 15, ha='center', va='center', fontstyle='italic', color='#555555', linespacing=1.15)

    # ---------------- state estimate out ----------------
    ax.add_patch(FancyArrowPatch((320, 940), (320, 1012), arrowstyle='-|>', mutation_scale=28, color=ORANGE, lw=5))
    T(350, 965, r'$\hat{z}_t$', 19, ha='left', va='center', color=ORANGE)
    T(350, 1000, 'state estimate', 15, ha='left', va='center', fontstyle='italic', color=ORANGE)
    T(320, 1055, 'Unknown system + state observer schematic.', 13.5, ha='center', va='center',
      fontweight='bold', color='#333333')

    buf = io.BytesIO(); fig.savefig(buf, format='png', facecolor='white'); plt.close(fig)
    buf.seek(0); return Image.open(buf).convert('RGB')


if __name__ == '__main__':
    frames = []
    for k in range(N_FRAMES):
        q = frame(k).quantize(colors=96, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
        q.info = {}; frames.append(q)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=MS, loop=0, optimize=False)
    print('saved', out, len(frames), 'frames')
