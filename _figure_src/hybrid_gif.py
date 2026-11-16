"""Animated hybrid figure: 11 softmax-attention layers + 1 swappable last layer.

Frame k swaps the last layer to variant k (pure GPT -> Mamba -> GDN -> KLA) and
reveals the matching bars (average zero-shot accuracy at 45M and 180M).
Numbers are from the paper / poster hybrid figure.
"""
import io
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image

plt.rcParams.update({'font.family': 'Arial', 'mathtext.fontset': 'stixsans', 'font.size': 14})

INK, MUTED = '#222222', '#666666'
VARIANTS = [  # name, last-layer label, colour, (45M, 180M)
    ('GPT (pure)', 'Softmax attention', '#a9a9a9', (34.78, 42.20)),
    ('GPT + Mamba', 'Mamba', '#3f3fa6', (36.34, 42.25)),
    ('GPT + GDN', 'Gated DeltaNet', '#4aa64a', (37.21, 43.28)),
    ('GPT + KLA (ours)', 'KLA', '#bb55d4', (38.33, 44.95)),
]
ATTN_FILL, ATTN_EDGE = '#ececec', '#9a9a9a'


def frame(k):
    fig = plt.figure(figsize=(13.5, 6.6), dpi=100)

    # ---------------- left: the 12-layer stack (styled like Figure 3) ----------------
    ax = fig.add_axes([0.0, 0.0, 0.40, 1.0]); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis('off')
    ax.text(50, 96, 'A 12-layer GPT, one layer swapped', ha='center', va='center', fontsize=16, fontweight='bold', color=INK)
    x0, x1, h, gap = 24, 70, 3.9, 2.2
    GREEN_FILL, GREEN_EDGE = '#d5e8d4', '#82b366'

    def block(y, fill, edge, text, hh=h, lw=1.4, ghosts=True, tcol=INK, bold=False, size=12):
        if ghosts:                                    # offset 'ghost' copies behind, as in Figure 3
            for off in (2.4, 1.2):
                ax.add_patch(FancyBboxPatch((x0 + off, y), x1 - x0, hh, boxstyle='round,pad=0,rounding_size=1.2',
                                            fc='white', ec=edge, lw=1.0, alpha=0.55))
        ax.add_patch(FancyBboxPatch((x0, y), x1 - x0, hh, boxstyle='round,pad=0,rounding_size=1.2', fc=fill, ec=edge, lw=lw))
        ax.text((x0 + x1) / 2, y + hh / 2, text, ha='center', va='center', fontsize=size, color=tcol,
                fontweight='bold' if bold else 'normal')

    y = 3
    block(y, GREEN_FILL, GREEN_EDGE, 'Token embeddings', ghosts=False)
    y += h + gap
    first_attn = y
    for i in range(11):
        block(y, ATTN_FILL, ATTN_EDGE, 'Softmax attention', size=11.5, tcol='#555555')
        y += h + gap
    last_attn_top = y - gap
    # bracket for the 11 attention layers
    ax.plot([x0 - 4, x0 - 6, x0 - 6, x0 - 4], [first_attn, first_attn, last_attn_top, last_attn_top], color=MUTED, lw=1.4)
    ax.text(x0 - 8, (first_attn + last_attn_top) / 2, '× 11', ha='right', va='center', fontsize=14, color=MUTED)
    # the swappable last layer
    name, label, col, _ = VARIANTS[k]
    hl = h * 1.3
    block(y, col, INK, label, hh=hl, lw=2.2, tcol='white' if k else INK, bold=True, size=14.5)
    ax.text(x1 + 6, y + hl / 2, 'layer 12', ha='left', va='center', fontsize=12.5, color=INK, fontstyle='italic')
    y += hl + gap
    block(y, GREEN_FILL, GREEN_EDGE, 'Language-model head', ghosts=False)

    # ---------------- right: bars revealed up to variant k ----------------
    bx = fig.add_axes([0.47, 0.14, 0.50, 0.72])
    width = 0.19
    for j, (vname, _, vcol, vals) in enumerate(VARIANTS):
        if j > k:
            continue
        for g, v in enumerate(vals):
            xpos = g + (j - 1.5) * width
            current = j == k
            bx.bar(xpos, v - 33, width * 0.92, bottom=33, color=vcol,
                   edgecolor=INK if current else vcol, linewidth=2.2 if current else 0.6, alpha=1.0 if current else 0.75)
            bx.text(xpos, v + 0.25, f'{v:.2f}', ha='center', va='bottom', fontsize=12,
                    fontweight='bold' if current else 'normal', color=INK)
    bx.set_xticks([0, 1]); bx.set_xticklabels(['45M', '180M'], fontsize=15)
    bx.set_xlim(-0.55, 1.55); bx.set_ylim(33, 46.5)
    bx.set_ylabel('Avg. zero-shot accuracy (%)', fontsize=14, color=INK)
    bx.set_xlabel('Model size (parameters)', fontsize=14, color=INK)
    bx.grid(axis='y', color='#e6e6e6', lw=0.9); bx.set_axisbelow(True)
    for side in ('top', 'right'):
        bx.spines[side].set_visible(False)
    bx.tick_params(axis='y', labelsize=12.5)
    bx.set_title('Pure GPT vs. hybrids', fontsize=16, fontweight='bold', color=INK, pad=12)
    # legend: all four, current one bold
    for j, (vname, _, vcol, _) in enumerate(VARIANTS):
        bx.text(0.02, 0.97 - j * 0.075, '■', transform=bx.transAxes, color=vcol, fontsize=16, va='top')
        bx.text(0.07, 0.965 - j * 0.075, vname, transform=bx.transAxes, fontsize=13, va='top',
                color=INK if j <= k else '#b5b5b5', fontweight='bold' if j == k else 'normal')

    buf = io.BytesIO(); fig.savefig(buf, format='png', facecolor='white'); plt.close(fig)
    buf.seek(0); return Image.open(buf).convert('RGB')


if __name__ == '__main__':
    out = sys.argv[1]
    for k in range(4):                          # save each frame straight away (low-memory machines)
        f = frame(k); f.save(out + f'/hyb_f{k}.png'); f.close()
    frames = [Image.open(out + f'/hyb_f{k}.png') for k in range(4)]
    frames[-1].save(out + '/kla_hybrid_static.png')
    pal = [f.quantize(colors=64, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE) for f in frames]
    pal[0].save(out + '/kla_hybrid.gif', save_all=True, append_images=pal[1:],
                duration=[1800, 1800, 1800, 3500], loop=0, optimize=False)
    print('ok', frames[0].size)
