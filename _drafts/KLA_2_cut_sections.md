---
layout: distill
title: KLA Part 2 - cut / commented-out material
published: false
---

Archived 2026-11-16 from _posts/2026-11-16-KLA_2.md before removing all HTML comments.
Each block is preceded by the line number it had in the post.


===== from line 74 =====

<!--
  ──────────────────────────────────────────────────────────────────
  AUTHORING NOTE (draft kla_part2_new.md, assembled 2026-10-28)
  ──────────────────────────────────────────────────────────────────

  Base = icml2026/kla_part2.md (untouched; kept as fallback).
  Merged in: handwritten notes pp. 7-10.

  INTRO: everything from the H1 down to the end of "Challenges We
  Encountered When Using Kalman Filters as LLM Sequence Mixers" is
  the author's own text,
  used verbatim as supplied on 2026-10-28. It replaces the earlier
  drafted lead (the 144 GB / four-level-storytelling version) and
  also absorbs the old "Where We Left Off" and "Two Roadblocks"
  sections, since it states the two challenges itself. Do not
  rewrite without asking.

  Everything from "The Answer" onward keeps the voice of the
  previous draft.

  Note on naming: the Plaud transcript alternates between "Kalman
  linear attention" and "kernel linear attention". Assuming that is
  transcription noise and using "Kalman" throughout - flag if not.
-->

===== from line 154 =====

<!-- Commented out for now: "The Answer" section
## The Answer — A Sequence Mixer Built From a Filter

**Challenge 1 — parallelization: yes.** Kalman filter updates *can* be parallelised. Written in the right coordinates the recursion is associative, and associative recursions go on a parallel scan. That is §1 below, and it is the technical heart of the post.

**Challenge 2 — learnable parameterisation:** we stop pretending the filter parameters are known and let the network produce them. Concretely, we propose a sequence-mixing layer called **KLA**, in which the filter infers a latent state $z_t$ from a per-token **value embedding** $v_t$, under the generative model

$$
z_t \;=\; a_t\, z_{t-1} + w_t,
\qquad\qquad
v_t \;=\; k_t\, z_t + \eta_t,
$$

with zero-mean noise and known second moments:

$$
Q_t = \mathbb{E}\!\left[w_t w_t^\top\right],\quad \mathbb{E}[w_t] = 0,
\qquad\qquad
R_t = \mathbb{E}\!\left[\eta_t \eta_t^\top\right],\quad \mathbb{E}[\eta_t] = 0 .
$$

Read it the way a control engineer would, then re-read it the way a sequence modeller would.

The control engineer sees a bog-standard linear state-space model: a latent state that decays and gets kicked by process noise, observed through a measurement map $k_t$ with observation noise $\eta_t$. The sequence modeller sees something else — the "observation" $v_t$ is a **value projection of the current token**, the "measurement map" $k_t$ is a **key projection of the current token**, and the latent $z_t$ is the layer's **recurrent state**. The transition $a_t$, the process noise $Q_t$ and the observation noise $R_t$ are all per-token, all produced by small projections of the token embedding, all learnable.

That is the whole trick in one line: *the filter's "sensor model" is a function of the token.* A classical KF has one fixed sensor and estimates the state of one fixed system. KLA has a sensor whose reliability changes with every token it reads, which is what lets one filter serve as a general-purpose mixer rather than a bespoke estimator.

Note what we have *not* assumed. There is no Gaussian anywhere in the model above — just first and second moments, exactly as in Part 1. We will reintroduce a Gaussian in a moment, but only as an algorithmic convenience, and we will be explicit about where.

-->

===== from line 197 =====

<!-- Commented out for now:
This is the step where the Gaussian quietly comes back, and it is worth being honest about it. The generative model above assumes no distributional form. But to *derive* the information-form recursion — to write "the posterior" as a pair $(\eta_t, \Lambda_t)$ and propagate it in closed form — it is enormously convenient to treat the posterior as Gaussian. We do. The Gaussian is a device for getting a clean algebraic recursion, not an assumption about language; the estimator we end up with is still the best *linear* one under second moments alone, which is what Part 1 bought us. (More on this in *Why Call It "Attention"?* below.)
-->

===== from line 229 =====

<!-- Commented out for now:
It is also, incidentally, where the "non-linear" claim from the introduction is paid for: *fractional*-linear is not linear. The denominator $(Cx+D)^{-1}$ means KLA's state update divides by a quantity that depends on the data, which no amount of tuning will get out of a Mamba-style linear recurrence.
-->

===== from line 234 =====

<!-- TODO: figure — Möbius composition diagram (chain of two filters → single matrix product). -->

===== from line 430 =====

<!-- Commented out for now: "Why Call It Attention?" section
## Why Call It "Attention"?

Two complementary intuitions justify the name.

**(a) Attention as filtering.** Biological attention is not a softmax — it is closer to a *filter*: you weight incoming evidence by its expected reliability, and your weighting is updated as new evidence arrives. The KF does exactly this: the **Kalman gain** $K_t$ is a precision-weighted balance between prior belief and incoming observation. In KLA the per-token *uncertainty* $\sigma^z_t$ plays the role attention scores play in a Transformer — telling downstream layers *how much to trust* each output.

**(b) Attention as online learning.** A growing line of work<d-cite key="yang2024gla"></d-cite><d-cite key="schlag2021linear"></d-cite> reads a linear-attention update as one step of *online learning* on a per-token regression objective. KLA fits cleanly into this picture: the information-form update is a **natural-gradient step** on a weighted-least-squares loss, where the **Fisher information matrix** *is* the precision $\Lambda_t$. In symbols,

$$
\theta_{t+1} \;=\; \theta_t \;-\; F^{-1} \nabla \ell_t,
\qquad F = \Lambda_t.
$$

So KLA is "attention" in the same sense that Linear Attention, GLA, and DeltaNet are — but with the cleanest possible derivation: it is the **Bayes-optimal** online learner under linear-Gaussian assumptions.

> **🟦 KLA is to existing SSMs what natural gradient is to vanilla GD.**
>
> Recent work re-reads each modern recurrent layer as the solution to an online learning objective. The other architectures all use **scalar weights** on isotropic least-squares losses — corresponding to *one-step gradient descent*. KLA replaces the scalar weights with a **matrix-valued precision** that evolves recursively from the previous posterior — corresponding to *one-step natural gradient* with the Fisher matrix as the preconditioner.

| Method | Online learning update | Geometry |
|---|---|---|
| Linear Attention | $S_t = S_{t-1} + v_t k_t^\top$ | Hebbian, no preconditioning |
| Mamba | $S_t = \alpha_t\, S_{t-1} + v_t k_t^\top$ | + scalar forgetting |
| Gated DeltaNet | $S_t = S_{t-1}\,\alpha_t (I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$ | + scalar gate (delta rule) |
| **KLA (ours)** | $z_t^{+} = (\lambda_t^{+})^{-1}\!\bigl(\lambda_t^{-} A z_{t-1}^{+} + k_t^\top (\sigma^v_t)^{-1} v_t\bigr)$ | **online natural gradient** (recursive Fisher = $\lambda_t^{-}$) |

This is also why "Gaussianity" is *sufficient but not necessary* for the Kalman filter to make sense as an attention layer, and it closes the loop on the caveat we flagged in §1. Kalman (1960) only assumed (i) zero-mean noise, (ii) known second moments, (iii) uncorrelatedness — no distributional form. Under those alone, the filter is the **Best Linear Unbiased Estimator (BLUE)**. Under additionally Gaussian noise, it is the *Bayes-optimal* estimator. Either way, the natural-gradient picture above goes through.

<!~~ TODO: figure — side-by-side, "attention as filtering" cartoon vs "attention as online learning" cartoon. ~~>
-->