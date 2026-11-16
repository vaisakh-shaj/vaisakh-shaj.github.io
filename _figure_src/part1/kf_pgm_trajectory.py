"""
Kalman filter PGM + 1-D trajectory + Predict/Update equations panel.

Layout (top: PGM | equations,  middle/bottom: trajectory panels full-width):

  ┌─────────────────────────────────────┬───────────────────────┐
  │  PGM strip (latents + sparse obs)   │  Predict block        │
  │  z_0─→z_1─→…─→z_10                  │  μ_t⁻ = A μ_{t-1}     │
  │           │     │                   │  P_t⁻ = APAᵀ + Q      │
  │          y_2   y_4                  ├───────────────────────┤
  │  (back-arrows visible only for      │  Update block         │
  │   updates that have already fired)  │  K_t = …              │
  │                                     │  μ_t = μ_t⁻ + K_t(...)│
  ├─────────────────────────────────────┴───────────────────────┤
  │  Position panel: true p(t), red obs, KF mean + ±2σ          │
  ├─────────────────────────────────────────────────────────────┤
  │  Velocity panel: true v(t), KF mean + ±2σ (no obs)          │
  └─────────────────────────────────────────────────────────────┘

Phase rhythm:
  init   — t=0   (1 frame)
  for t=1..10:
    predict (always)
    if t ∈ OBS_TIMES (= {2,4,6,8,10}):
      obs       (y_t arrives, no update yet)
      update    (Bayes fuses; KF mean snaps; back-arrow appears)

Persistence rules:
  - latent z-nodes ALWAYS white (no orange fill)
  - dynamics arrow z_{t-1} → z_t turns orange when its predict fires
    AND STAYS orange for all subsequent frames
  - blue dashed back-arrow y_t ⇢ z_t is HIDDEN until its update fires;
    then visible and stays visible (with red highlight only on the
    update frame itself)
  - y-nodes turn red the moment the obs arrives and stay red

21 frames @ 2 fps -> ~10.5 s GIF.
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import (Arc, Circle, FancyArrowPatch, FancyBboxPatch,
                                Polygon, Rectangle)
from matplotlib.animation import FuncAnimation, PillowWriter
import matplotlib as mpl
mpl.rcParams.update({"mathtext.fontset": "stix", "font.family": "Arial"})


def colored_title(ax, parts, y=1.06, fontsize=15):
    """Draw a centred title made of differently-coloured pieces: parts = [(text, colour, weight)]."""
    fig = ax.figure
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    texts, widths = [], []
    for txt, col, wt in parts:
        t = ax.text(0, y, txt, transform=ax.transAxes, color=col, fontsize=fontsize,
                    fontweight=wt, ha="left", va="bottom")
        bb = t.get_window_extent(renderer=r).transformed(ax.transAxes.inverted())
        texts.append(t); widths.append(bb.width)
    x = 0.5 - sum(widths) / 2
    for t, w in zip(texts, widths):
        t.set_x(x); x += w


# ============================================================================
# Constants
# ============================================================================
T = 11
DT = 1.0
OBS_TIMES = (2, 4, 6, 8, 10)
SEED = 3

# Colour palette
COL_LATENT     = "white"
COL_OBS_DEFAULT = "#cccccc"
COL_OBS_ACTIVE  = "#d83a3a"          # red — obs has arrived
COL_INFERENCE   = "#2e8b57"          # GREEN — back-arrows (was blue; user wants
                                     # inference arrows green to match update theme)
COL_UPDATE_HALO = "#d83a3a"          # red — active-update pulse
COL_PREDICT     = "#e07a3c"          # orange — dynamics arrow / predict
COL_TRUE        = "#1f4e9e"          # blue
COL_KF          = "#e07a3c"          # orange
COL_BOX_PRED    = "#fde2c4"          # light orange — predict box flash
COL_BOX_UPD     = "#c8e6c9"          # light GREEN  — update box flash (was light red)
COL_PRIOR       = "#fde2c4"          # light orange (prior band / err bar)
COL_POST        = "#e07a3c"          # dark orange  (kept for legacy, e.g. KF mean line)
COL_POST_GREEN  = "#2e8b57"          # sea green    — posterior (after update)
COL_BAND_POST   = "#a8d8b9"          # light green  — posterior uncertainty band
COL_K           = "#704020"          # brown — Kalman gain row

# Override COL_UPDATE_HALO from red to green — semantic shift requested by user:
# "update-related" things are GREEN, while "observation-arrival" things stay RED.
COL_UPDATE_HALO = COL_POST_GREEN


# ============================================================================
# Kalman filter simulation  (1-D state: position p, velocity v)
# ============================================================================
class KFSimulation:
    def __init__(self):
        rng = np.random.default_rng(SEED)
        self.A = np.array([[1.0, DT],
                           [0.0, 1.0]])
        self.H = np.array([[1.0, 0.0]])
        # Filter Q (slightly bumped vs the reference's 0.02 because we have
        # only every-other-step observations, so the constant-velocity model
        # needs more slack to track v(t) = 0.825·cos(0.55 t) between updates).
        self.Q = np.diag([1e-4, 0.05])
        self.R = np.array([[0.20 ** 2]])

        self.times = np.arange(T) * DT
        # Generative truth — same form as the reference code:
        #   p(t) = 1.5 sin(0.55 t),  v(t) = 1.5 · 0.55 cos(0.55 t)
        self.true_states = np.stack([
            np.array([1.5 * np.sin(0.55 * t),
                      0.825 * np.cos(0.55 * t)])
            for t in self.times
        ])

        # Observation noise σ = 0.20 (close to the ref's 0.25).
        self.obs = {}
        for t_idx in range(T):
            if t_idx in OBS_TIMES:
                p_true = self.true_states[t_idx, 0]
                self.obs[t_idx] = np.array([p_true + rng.normal(0, 0.20)])

        self.history = []
        x_hat = np.array([self.true_states[0, 0], 0.0])
        # P_0 mirrors the reference's diag([0.05, 0.10]) (1-D analogue).
        P = np.diag([0.05, 0.05])

        self.history.append(dict(
            t=0,
            mu_minus=x_hat.copy(), P_minus=P.copy(),
            mu_post=x_hat.copy(),  P_post=P.copy(),
            y_obs=None,
        ))
        for t_idx in range(1, T):
            mu_minus = self.A @ x_hat
            P_minus  = self.A @ P @ self.A.T + self.Q
            if t_idx in OBS_TIMES:
                y = self.obs[t_idx]
                S = self.H @ P_minus @ self.H.T + self.R
                K = P_minus @ self.H.T @ np.linalg.inv(S)
                mu_post = mu_minus + (K @ (y - self.H @ mu_minus)).flatten()
                P_post  = (np.eye(2) - K @ self.H) @ P_minus
            else:
                y = None
                mu_post = mu_minus
                P_post  = P_minus
            self.history.append(dict(
                t=t_idx,
                mu_minus=mu_minus, P_minus=P_minus,
                mu_post=mu_post,   P_post=P_post,
                y_obs=y,
            ))
            x_hat = mu_post
            P     = P_post


# ============================================================================
# PGM artist
# ============================================================================
class PGMArtist:
    R_NODE = 0.32
    Z_Y    = 0.85
    Y_Y    = -0.85

    def __init__(self, ax):
        self.ax = ax
        ax.set_xlim(-0.6, T - 0.4)
        ax.set_ylim(-1.95, 1.8)
        ax.set_aspect("equal")
        ax.axis("off")

        r = self.R_NODE

        self.z_nodes = {}
        self.y_nodes = {}
        self.fwd_arrows = {}
        self.emission_arrows = {}
        self.back_arrows = {}
        self.update_labels = {}

        # Latent nodes (always white)
        for t in range(T):
            zc = Circle((t, self.Z_Y), r,
                        fc=COL_LATENT, ec="black", lw=1.8, zorder=3)
            ax.add_patch(zc)
            self.z_nodes[t] = zc
            ax.text(t, self.Z_Y, rf"$z_{{{t}}}$",
                    ha="center", va="center", fontsize=14, zorder=4)

        # Obs nodes only at OBS_TIMES
        for t in OBS_TIMES:
            yc = Circle((t, self.Y_Y), r,
                        fc=COL_OBS_DEFAULT, ec="black", lw=1.8, zorder=3)
            ax.add_patch(yc)
            self.y_nodes[t] = yc
            ax.text(t, self.Y_Y, rf"$o_{{{t}}}$",
                    ha="center", va="center", fontsize=14, zorder=4)

        # Forward dynamics arrows (between every consecutive z-pair)
        for t in range(T - 1):
            arr = FancyArrowPatch(
                (t + r, self.Z_Y), (t + 1 - r, self.Z_Y),
                arrowstyle="-|>", mutation_scale=10, lw=1.3,
                color="black", zorder=2,
            )
            ax.add_patch(arr)
            self.fwd_arrows[t] = arr

        # Emission + back-arrows + update labels — only at OBS_TIMES
        for t in OBS_TIMES:
            em = FancyArrowPatch(
                (t - 0.18, self.Z_Y - r),
                (t - 0.18, self.Y_Y + r),
                arrowstyle="-|>", mutation_scale=10, lw=1.3,
                color="black", zorder=2,
            )
            ax.add_patch(em)
            self.emission_arrows[t] = em

            bk = FancyArrowPatch(
                (t + 0.18, self.Y_Y + r),
                (t + 0.18, self.Z_Y - r),
                arrowstyle="-|>", mutation_scale=9, lw=1.0,
                color=COL_INFERENCE, linestyle=(0, (4, 2)),
                connectionstyle="arc3,rad=0.55", zorder=2,
            )
            bk.set_visible(False)         # hidden until its update fires
            ax.add_patch(bk)
            self.back_arrows[t] = bk

            txt = ax.text(t + 0.55, 0.0, "update",
                          color=COL_UPDATE_HALO, fontsize=10,
                          fontweight="bold", visible=False, zorder=5)
            self.update_labels[t] = txt

        # Phase title centred over the strip
        self.phase_text = ax.text(
            (T - 1) / 2.0, 1.55, "",
            ha="center", va="center", fontsize=16, fontweight="bold",
            zorder=5,
        )

        # Model summary BELOW the PGM (single line, as in the published figure)
        cx = (T - 1) / 2.0
        ax.text(cx, -1.62,
                r"$z_t = (p_t,\, v_t)^\top$  -  latent state  $\cdot$  "
                r"$o_t = H\, z_t + \varepsilon_t,\;\; H = (1\;\; 0),\;\; \varepsilon_t \sim \mathcal{N}(0,\, \Sigma^{\mathrm{obs}})$",
                ha="center", va="center", fontsize=15, color="#444", zorder=5)

    def set_state(self, current_t, phase, obs_arrived):
        # ---- forward dynamics arrows: orange for past predicts, persistent
        for t_arr, arr in self.fwd_arrows.items():
            already_fired = (
                phase != "init" and (
                    t_arr < current_t - 1
                    or (t_arr == current_t - 1)
                )
            )
            if already_fired:
                arr.set_color(COL_PREDICT)
                arr.set_linewidth(2.2 if t_arr < current_t - 1 else 2.8)
            else:
                arr.set_color("black")
                arr.set_linewidth(1.3)

        # ---- y-nodes: red once their obs has arrived; stay red
        for t_node, yc in self.y_nodes.items():
            arrived = (
                t_node < current_t
                or (t_node == current_t and phase in ("obs", "update")
                    and obs_arrived)
            )
            yc.set_facecolor(COL_OBS_ACTIVE if arrived else COL_OBS_DEFAULT)

        # ---- back-arrows: hidden by default; shown after update; persistent
        for t_arr, arr in self.back_arrows.items():
            past_update = t_arr < current_t
            current_update = (t_arr == current_t and phase == "update"
                              and obs_arrived)
            if past_update or current_update:
                arr.set_visible(True)
                if current_update:
                    arr.set_color(COL_UPDATE_HALO)
                    arr.set_linewidth(2.4)
                else:
                    arr.set_color(COL_INFERENCE)
                    arr.set_linewidth(1.1)
            else:
                arr.set_visible(False)

        # ---- "update" label: visible only on the active update frame
        for t_lbl, txt in self.update_labels.items():
            txt.set_visible(t_lbl == current_t and phase == "update"
                            and obs_arrived)

        # ---- phase title (NO equations — those live in the equations panel)
        if phase == "init":
            self.phase_text.set_text(r"$\mathbf{INIT}$  $\bullet$  $t=0$")
            self.phase_text.set_color("black")
        elif phase == "predict":
            self.phase_text.set_text(rf"$\mathbf{{PREDICT}}$  $\bullet$  "
                                     rf"$t={current_t}$")
            self.phase_text.set_color(COL_PREDICT)
        elif phase == "obs":
            self.phase_text.set_text(rf"observation $o_{{{current_t}}}$ "
                                     rf"arrives  $\bullet$  $t={current_t}$")
            self.phase_text.set_color(COL_OBS_ACTIVE)
        elif phase == "update":
            self.phase_text.set_text(rf"$\mathbf{{UPDATE}}$  $\bullet$  "
                                     rf"$t={current_t}$")
            self.phase_text.set_color(COL_UPDATE_HALO)


# ============================================================================
# Equations panel artist
# ============================================================================
class EquationArtist:
    """Two stacked boxes on the right of the PGM:
       PREDICT (top) — flashes orange during predict & obs
       UPDATE  (bottom) — flashes red during update."""

    def __init__(self, ax):
        self.ax = ax
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.04, 1.04)        # tiny margin so frame edges aren't clipped
        ax.axis("off")

        bw = 0.96
        bx = 0.02
        DIV = 0.61                # PREDICT / UPDATE boundary (no gap)

        # ---- Outer rounded frame (single visible boundary) ----
        self.frame = FancyBboxPatch(
            (bx, 0.0), bw, 1.0,
            boxstyle="round,pad=0.005,rounding_size=0.03",
            fc="white", ec="black", lw=1.4, zorder=1,
        )
        ax.add_patch(self.frame)

        # ---- Inner shading rectangles (no border), clipped to the rounded
        #      outer frame so the corners follow the frame's curvature. ----
        self.fill_predict = Rectangle(
            (bx, DIV), bw, 1.0 - DIV,
            fc="white", ec="none", zorder=1.1,
        )
        ax.add_patch(self.fill_predict)
        self.fill_predict.set_clip_path(self.frame)

        self.fill_update = Rectangle(
            (bx, 0.0), bw, DIV,
            fc="white", ec="none", zorder=1.1,
        )
        ax.add_patch(self.fill_update)
        self.fill_update.set_clip_path(self.frame)

        # ---- Divider line between the two halves ----
        divider = ax.plot([bx, bx + bw], [DIV, DIV],
                          color="black", lw=1.2, zorder=2)[0]
        divider.set_clip_path(self.frame)

        # ===== PREDICT half (top, y = DIV..1.0) =====
        ax.text(bx + bw / 2, 0.965, "PREDICT  (time update)",
                ha="center", va="top", fontsize=15, fontweight="bold", color=COL_PREDICT, zorder=3)
        ax.text(bx + bw / 2, 0.895,
                r"$p(z_t \mid o_{1:t-1})$ - prior estimate of $z_t$ given only past",
                ha="center", va="top", fontsize=11.5, fontstyle="italic", color="gray", zorder=3)
        ax.text(bx + bw / 2, 0.80, r"$\mu_t^- = A\, \mu_{t-1}$",
                ha="center", va="top", fontsize=15, zorder=3)
        ax.text(bx + bw / 2, 0.70, r"$P_t^- = A\, P_{t-1}\, A^\top + \Sigma^{\mathrm{proc}}$",
                ha="center", va="top", fontsize=15, zorder=3)

        # ===== UPDATE half (bottom, y = 0..DIV) =====
        ax.text(bx + bw / 2, 0.575, "UPDATE  (measurement update)",
                ha="center", va="top", fontsize=15, fontweight="bold", color=COL_POST_GREEN, zorder=3)
        ax.text(bx + bw / 2, 0.505,
                r"$p(z_t \mid o_{1:t})$ - posterior estimate of $z_t$ given past and present",
                ha="center", va="top", fontsize=11.5, fontstyle="italic", color="gray", zorder=3)
        ax.text(bx + bw / 2, 0.40, r"$\mu_t = \mu_t^- + K_t\,(o_t - H\mu_t^-)$",
                ha="center", va="top", fontsize=15, zorder=3)
        ax.text(bx + bw / 2, 0.28, r"$P_t = (I - K_t H)\, P_t^-$",
                ha="center", va="top", fontsize=15, zorder=3)
        ax.text(bx + bw / 2, 0.135,
                r"$\bf{Kalman\ gain}$  $K_t = P_t^- H^\top (H P_t^- H^\top + \Sigma^{\mathrm{obs}})^{-1}$",
                ha="center", va="top", fontsize=13, color=COL_K, zorder=3)

    def set_state(self, phase):
        if phase == "predict" or phase == "obs":
            self.fill_predict.set_facecolor(COL_BOX_PRED)
            self.fill_update .set_facecolor("white")
        elif phase == "update":
            self.fill_predict.set_facecolor("white")
            self.fill_update .set_facecolor(COL_BOX_UPD)
        else:                       # init
            self.fill_predict.set_facecolor("white")
            self.fill_update .set_facecolor("white")


# ============================================================================
# Trajectory artists  (position(t) and velocity(t), stacked, full width)
# ============================================================================
class TrajectoryArtist:
    def __init__(self, ax_pos, ax_vel, sim):
        self.sim = sim
        self.ax_pos = ax_pos
        self.ax_vel = ax_vel

        # Position panel
        ax_pos.set_xlim(-0.5, 10.5)
        ax_pos.set_ylim(-3.0, 4.0)
        ax_pos.set_ylabel(r"position $p$", fontsize=13)
        colored_title(ax_pos, [("Position  -  ", "#222", "bold"), ("true state", COL_TRUE, "bold"), (",  ", "#222", "bold"),
                               ("latent / inferred state", COL_KF, "bold"), (",  and noisy sensor reading ", "#222", "bold"),
                               (r"$o_t$", COL_OBS_ACTIVE, "normal")])
        for side in ("top", "right"):
            ax_pos.spines[side].set_visible(False)
        ax_pos.tick_params(labelbottom=False, labelsize=12)
        # ±2σ ribbon (variance band over the whole filtered history) — drawn
        # FIRST so the true path / mean line / dots layer on top of it.
        self.band_p = Polygon([[0, 0], [0, 0], [0, 0]], closed=True,
                              facecolor=COL_PRIOR, alpha=0.45,
                              edgecolor="none", zorder=2)
        ax_pos.add_patch(self.band_p)
        ax_pos.plot(sim.times, sim.true_states[:, 0],
                    color=COL_TRUE, lw=2.0, alpha=0.65, label=r"true $p(t)$")
        self.obs_scatter = ax_pos.scatter(
            [], [], color=COL_OBS_ACTIVE, s=55, edgecolors="black",
            linewidths=0.6, zorder=5, label=r"observations $o_t$",
        )
        self.kf_p_line, = ax_pos.plot([], [], color=COL_KF, lw=2.0,
                                      label=r"KF mean $\hat\mu_p$",
                                      zorder=4)
        self.kf_p_err,  = ax_pos.plot([], [], color=COL_POST, lw=10,
                                      alpha=0.55, solid_capstyle="butt",
                                      zorder=4)
        self.kf_p_dot,  = ax_pos.plot([], [], "o", color=COL_KF, markersize=10,
                                      markeredgecolor="black", markeredgewidth=1,
                                      zorder=6)
        ax_pos.legend(loc="upper right", fontsize=12, frameon=False)

        # Velocity panel
        ax_vel.set_xlim(-0.5, 10.5)
        ax_vel.set_ylim(-1.5, 1.5)
        ax_vel.tick_params(labelsize=12)
        ax_vel.set_xlabel(r"$t$", fontsize=14)
        ax_vel.set_ylabel(r"velocity $v$", fontsize=13)
        colored_title(ax_vel, [("Velocity  -  ", "#222", "bold"), ("true state", COL_TRUE, "bold"), (",  ", "#222", "bold"),
                               ("latent / inferred state", COL_KF, "bold"), ("   (no sensor)", "#777", "bold")])
        for side in ("top", "right"):
            ax_vel.spines[side].set_visible(False)
        self.band_v = Polygon([[0, 0], [0, 0], [0, 0]], closed=True,
                              facecolor=COL_PRIOR, alpha=0.45,
                              edgecolor="none", zorder=2)
        ax_vel.add_patch(self.band_v)
        ax_vel.plot(sim.times, sim.true_states[:, 1],
                    color=COL_TRUE, lw=2.0, alpha=0.65, label=r"true $v(t)$")
        self.kf_v_line, = ax_vel.plot([], [], color=COL_KF, lw=2.0,
                                      label=r"KF mean $\hat\mu_v$",
                                      zorder=4)
        self.kf_v_err,  = ax_vel.plot([], [], color=COL_POST, lw=10,
                                      alpha=0.55, solid_capstyle="butt",
                                      zorder=4)
        self.kf_v_dot,  = ax_vel.plot([], [], "o", color=COL_KF, markersize=10,
                                      markeredgecolor="black", markeredgewidth=1,
                                      zorder=6)
        ax_vel.legend(loc="upper right", fontsize=12, frameon=False)

    def _band_xy(self, current_t, phase, dim_idx):
        """Build (xy) polygon vertices for the ±2σ ribbon up to current_t.
        Past steps use P_post; current step uses P_minus or P_post depending
        on the phase, so the ribbon's right edge expands during predict and
        contracts during update."""
        times, lo, hi = [], [], []
        for tt in range(current_t + 1):
            h = self.sim.history[tt]
            if tt < current_t:
                mu  = h["mu_post"][dim_idx]
                var = h["P_post"][dim_idx, dim_idx]
            else:                                # live, mutating right edge
                if phase in ("predict", "obs"):
                    mu  = h["mu_minus"][dim_idx]
                    var = h["P_minus"][dim_idx, dim_idx]
                else:
                    mu  = h["mu_post"][dim_idx]
                    var = h["P_post"][dim_idx, dim_idx]
            sig = 2.0 * np.sqrt(max(var, 1e-9))
            times.append(self.sim.times[tt])
            lo.append(mu - sig)
            hi.append(mu + sig)
        if len(times) < 2:                        # init — degenerate single-x
            return [(times[0], hi[0]), (times[0], lo[0]), (times[0], lo[0])]
        return ([*zip(times, hi)]
                + [*zip(reversed(times), reversed(lo))])

    def set_state(self, current_t, phase):
        h = self.sim.history[current_t]

        # Variance ribbon (±2σ over the whole filtered history)
        self.band_p.set_xy(self._band_xy(current_t, phase, 0))
        self.band_v.set_xy(self._band_xy(current_t, phase, 1))
        # Band colour follows phase (orange for prior / init; green for posterior)
        band_fc = (COL_BAND_POST if phase == "update" else COL_PRIOR)
        self.band_p.set_facecolor(band_fc)
        self.band_v.set_facecolor(band_fc)

        # current step uses prior or posterior, depending on phase
        if phase in ("predict", "obs"):
            mu, P, fc = h["mu_minus"], h["P_minus"], COL_PRIOR
        elif phase == "update":
            mu, P, fc = h["mu_post"],  h["P_post"],  COL_POST_GREEN
        else:                                                    # init
            mu, P, fc = h["mu_post"],  h["P_post"],  COL_PRIOR

        # KF mean trajectory through current step
        ts, ps, vs = [], [], []
        for tt in range(current_t + 1):
            state = mu if tt == current_t else self.sim.history[tt]["mu_post"]
            ts.append(self.sim.times[tt])
            ps.append(state[0])
            vs.append(state[1])
        self.kf_p_line.set_data(ts, ps)
        self.kf_v_line.set_data(ts, vs)

        cur_t = self.sim.times[current_t]
        self.kf_p_dot.set_data([cur_t], [mu[0]])
        self.kf_v_dot.set_data([cur_t], [mu[1]])

        sig_p = 2 * np.sqrt(max(P[0, 0], 1e-9))
        sig_v = 2 * np.sqrt(max(P[1, 1], 1e-9))
        self.kf_p_err.set_data([cur_t, cur_t], [mu[0] - sig_p, mu[0] + sig_p])
        self.kf_v_err.set_data([cur_t, cur_t], [mu[1] - sig_v, mu[1] + sig_v])
        self.kf_p_err.set_color(fc)
        self.kf_v_err.set_color(fc)

        # observation scatter — show all that have already arrived
        obs_pts = []
        for t_obs in OBS_TIMES:
            arrived = t_obs < current_t or (
                t_obs == current_t and phase in ("obs", "update")
            )
            if arrived:
                obs_pts.append((self.sim.times[t_obs], self.sim.obs[t_obs][0]))
        self.obs_scatter.set_offsets(np.array(obs_pts) if obs_pts
                                     else np.empty((0, 2)))


# ============================================================================
# Corridor artist  —  spatial 1-D view (4th panel)
# ============================================================================
class CorridorArtist:
    """Two aligned spatial lanes; labels never follow or overlap the markers."""

    def __init__(self, ax, sim):
        from matplotlib.lines import Line2D
        from matplotlib import transforms
        self.ax, self.sim = ax, sim
        ax.set_xlim(-3, 4)
        ax.set_ylim(-.45, 2.15)
        ax.set_yticks([])
        ax.set_xlabel(r"position $p$ (same scale for both lanes)", fontsize=11, labelpad=3)
        ax.tick_params(axis='x', labelsize=10, colors='#687786', length=3)
        for side in ('top', 'right', 'left'):
            ax.spines[side].set_visible(False)
        ax.spines['bottom'].set_color('#d5dfe7')
        ax.set_title('Inside the corridor: the person moves; the filter estimates',
                     fontsize=14, fontweight='bold', color='#293e50', pad=8)
        # Labels occupy a fixed left gutter; neither marker can enter it.
        for y in (1.05, .15):
            ax.plot([-2.25, 3.8], [y, y], color='#e1e8ed', lw=3,
                    solid_capstyle='round', zorder=0)
        ax.text(-2.92, 1.05, 'ACTUAL', fontsize=10, color=COL_TRUE,
                weight='bold', va='center')
        ax.text(-2.92, .15, 'ESTIMATE', fontsize=10, color=COL_KF,
                weight='bold', va='center')
        self.status = ax.text(.5, .96, '', transform=ax.transAxes,
                              ha='center', va='top', fontsize=12,
                              weight='bold', color='#536778')
        self.band, = ax.plot([], [], lw=19, alpha=.22,
                             solid_capstyle='round', zorder=2)
        self.interval, = ax.plot([], [], lw=1.5, zorder=3)
        self.dot, = ax.plot([], [], 'o', markersize=9,
                           markeredgecolor='white', markeredgewidth=1.3, zorder=5)
        self.guide, = ax.plot([], [], '--', color=COL_OBS_ACTIVE,
                             lw=1.1, alpha=.65, zorder=1)
        self.pin, = ax.plot([], [], 'v', color=COL_OBS_ACTIVE,
                           markersize=9, zorder=5)
        # Person drawn in physical point units so the silhouette keeps its proportions.
        self.person_transform = transforms.Affine2D()
        person_coords = self.person_transform + ax.transData
        self.person_head = Circle((0, .18), .065, facecolor=COL_TRUE,
                                   edgecolor='none', transform=person_coords, zorder=5)
        ax.add_patch(self.person_head)
        self.torso, = ax.plot([0, 0], [.08, -.10], color=COL_TRUE, lw=5,
                              solid_capstyle='round', transform=person_coords, zorder=5)
        self.arms, = ax.plot([-.12, 0, .12], [-.04, .055, -.04],
                             color=COL_TRUE, lw=3, solid_capstyle='round',
                             transform=person_coords, zorder=5)
        self.legs, = ax.plot([-.10, 0, .10], [-.30, -.09, -.30],
                             color=COL_TRUE, lw=3.5, solid_capstyle='round',
                             transform=person_coords, zorder=5)
        ax.text(.985, .04, r'band: $\pm 2\sigma$', transform=ax.transAxes,
                ha='right', fontsize=10, color='#687786')

    def set_state(self, current_t, phase):
        h = self.sim.history[current_t]
        prior = phase in ('predict', 'obs')
        mu = h['mu_minus'][0] if prior else h['mu_post'][0]
        var = h['P_minus'][0, 0] if prior else h['P_post'][0, 0]
        col = COL_KF if prior or phase == 'init' else COL_POST_GREEN
        sd = 2 * np.sqrt(max(var, 1e-9))
        self.band.set_data([mu-sd, mu+sd], [.15, .15])
        self.interval.set_data([mu-sd, mu+sd], [.15, .15])
        self.dot.set_data([mu], [.15])
        for artist in (self.band, self.interval, self.dot):
            artist.set_color(col)
        true_p = self.sim.true_states[current_t, 0]
        self.person_transform.clear().scale(.38, 1).translate(true_p, 1.13)
        show = current_t in OBS_TIMES and phase in ('obs', 'update')
        if show:
            obs = self.sim.obs[current_t][0]
            self.guide.set_data([obs, obs], [-.13, 1.5])
            self.pin.set_data([obs], [1.5])
        else:
            self.guide.set_data([], [])
            self.pin.set_data([], [])
        messages = {
            'init': ('Start with an estimate and its uncertainty', '#536778'),
            'predict': ('Predict: advance the estimate and propagate uncertainty', COL_KF),
            'obs': ('Observe: a noisy position reading arrives', COL_OBS_ACTIVE),
            'update': ('Update: correct the estimate and narrow the band', COL_POST_GREEN),
        }
        message, color = messages[phase]
        self.status.set_text(message)
        self.status.set_color(color)


# ============================================================================
# Main
# ============================================================================
def main():
    sim = KFSimulation()

    fig = plt.figure(figsize=(15, 13.5), dpi=100)
    fig.text(0.5, 0.975, "Kalman Filtering in Action", ha="center", va="top",
             fontsize=22, fontweight="bold")
    fig.text(0.5, 0.948, "Tracking position and velocity from sparse, noisy sensor pings.",
             ha="center", va="top", fontsize=13, fontstyle="italic", color="#555")
    gs = gridspec.GridSpec(
        4, 2,
        height_ratios=[2.1, 1.0, 1.0, 1.15],
        width_ratios=[1.35, 1.0],
        hspace=0.45, wspace=0.10,
        left=0.05, right=0.975, top=0.915, bottom=0.05,
    )
    ax_pgm  = fig.add_subplot(gs[0, 0])
    ax_eq   = fig.add_subplot(gs[0, 1])
    ax_pos  = fig.add_subplot(gs[1, :])
    ax_vel  = fig.add_subplot(gs[2, :], sharex=ax_pos)
    ax_anim = fig.add_subplot(gs[3, :])             # NEW spatial corridor

    pgm      = PGMArtist(ax_pgm)
    eqs      = EquationArtist(ax_eq)
    traj     = TrajectoryArtist(ax_pos, ax_vel, sim)
    corridor = CorridorArtist(ax_anim, sim)

    # Frame schedule:
    #   t=0: init
    #   t=1..10: predict, then (obs, update) only when t in OBS_TIMES
    frames = [(0, "init")]
    for t in range(1, T):
        frames.append((t, "predict"))
        if t in OBS_TIMES:
            frames.append((t, "obs"))
            frames.append((t, "update"))

    def make_frame(idx):
        t, phase = frames[idx]
        obs_arrived = (t in OBS_TIMES)
        pgm.set_state(t, phase, obs_arrived)
        eqs.set_state(phase)
        traj.set_state(t, phase)
        corridor.set_state(t, phase)
        return []

    ani = FuncAnimation(fig, make_frame, frames=len(frames),
                        interval=1000, repeat=True, blit=False)

    out_dir = Path(__file__).resolve().parent / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "kf_pgm_trajectory.gif"
    ani.save(out_path, writer=PillowWriter(fps=1))
    print(f"Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB, "
          f"{len(frames)} frames @ 1 fps)")


if __name__ == "__main__":
    main()
