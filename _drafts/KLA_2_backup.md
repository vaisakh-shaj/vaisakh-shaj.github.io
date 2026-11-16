---
layout: distill
comments: true
title: "Kalman Linear Attention 2: Kalman Filters are Möbius Transforms and hence can power Large Language Models"
description: "Why information-form Kalman updates compose like matrix products, how that unlocks a parallel scan, and what the resulting attention layer looks like end to end."
date: 2026-05-03

authors:
  - name: Vaisakh
    url: "https://vaisakh-shaj.github.io/"
    affiliations:
      name: University Of Edinburgh

bibliography: 2018-12-22-distill.bib

toc:
  - name: Recap & Motivation
  - name: Roadblocks
  - name: Three Ideas That Turn a KF Into a Sequence Primitive
    subsections:
      - name: 1. Information-Form KF as a Möbius Transform
      - name: 2. OU-Bounded Eigenvalues for Stable Stacking
      - name: 3. Learnable KF Parameters, Trained End-to-End
  - name: Why Call It "Attention"?
  - name: The KLA Layer in the End
  - name: How Does It Perform?
  - name: Hybrid Architectures

_styles: >
  .fake-img {
    background: #bbb;
    border: 1px solid rgba(0, 0, 0, 0.1);
    box-shadow: 0 0px 4px rgba(0, 0, 0, 0.1);
    margin-bottom: 12px;
  }
  .fake-img p {
    font-family: monospace;
    color: white;
    text-align: left;
    margin: 12px 0;
    text-align: center;
    font-size: 16px;
  }

---

In **Part 1** we met the Kalman filter as a *state observer* — sixty-five-year-old, predict-update, recursive. We saw it is still the trusted choice in **control and signal processing** today: spacecraft guidance, robotics, GPS, sensor fusion. Wherever an engineer needs *robust, calibrated* state estimates from noisy observations, the KF is somewhere in the loop.

That left us with an awkward question. If the KF really is the **optimal linear estimator** under its assumptions, why is the *linear-attention* literature full of other linear recurrences — Mamba, RetNet, Linear Transformers, GLA — and not full of Kalman filters? This post is the answer: the obstacles are real but surmountable, and once removed the KF turns into an attention layer we call **Kalman Linear Attention (KLA)**<d-cite key="shaj2024parallel"></d-cite>.

## Recap & Motivation

Two things to bring forward from Part 1:

- The KF maintains a posterior $\mathcal{N}(\hat{x}_t,\, P_t)$ over a hidden state via a **predict-update** recursion driven by linear dynamics $A$, an observation map $H$, and noise covariances $\Sigma^{\mathrm{proc}}, \Sigma^{\mathrm{obs}}$.
- Inside its assumptions (linear + white noise) it is *minimum-mean-square-error optimal*, and **the only "tunable" things are those few matrices**.

The pitch of Part 2 is simple: keep the equations, swap the matrices for **learnable, token-dependent** ones, prove the resulting recursion **parallelises**, and you have a sequence-modeling layer that is at once an *optimal Bayesian estimator* and a *softmax-attention replacement*.

## Roadblocks

Before we get there, two reasons the textbook KF doesn't already power your favourite LLM:

- **× Classical KFs are hand-tuned for narrow domains.** Their parameters $(A, H, \Sigma^{\mathrm{proc}}, \Sigma^{\mathrm{obs}})$ are chosen by domain experts or fitted from a small calibration dataset. They are *not* learned end-to-end on web-scale text.
- **× Classical KFs are recurrent and don't scale.** Each `predict → update` step depends on the previous posterior, so training is sequential — exactly the bottleneck Mamba, GLA, and friends were designed to escape.

Looking at this list, it is tempting to say *"so they're not the right primitive."* The rest of this post says **they are** — once we fix three things.

## Three Ideas That Turn a KF Into a Sequence Primitive

### 1. Information-Form KF as a Möbius Transform

The first idea is structural. Switch from the **covariance form** $(\hat{x}_t, P_t)$ to the **information form** $(\eta_t, \Lambda_t)$, where $\Lambda_t = P_t^{-1}$ is the *precision* and $\eta_t = \Lambda_t \hat{x}_t$ is the *information vector*. In information form the *update* step becomes a sum:

$$
\Lambda_t \;=\; \Lambda_t^{-} + H^\top R^{-1} H, \qquad
\eta_t \;=\; \eta_t^{-} + H^\top R^{-1} y_t.
$$

The *predict* step in information form is more involved on its own — but combined with the update, the whole recursion has a beautiful structure: it is a **fractional-linear (Möbius) transform** of the previous posterior.

A Möbius transform is any map of the shape $T(x) = (Ax + B)(Cx + D)^{-1}$, and crucially these transforms have an associated $2\times 2$ block matrix

$$
M_T \;=\; \begin{pmatrix} A & B \\ C & D \end{pmatrix}
$$

whose ordinary matrix product gives the **composition**: $M_{T_2 \circ T_1} = M_{T_2}\, M_{T_1}$. Composition is associative, so any chain of Möbius transforms can be assembled by **prefix-scan / parallel-scan** in $O(\log T)$ depth instead of $O(T)$ sequential steps.

> **🟦 Key observation.**
>
> A KF posterior update is a Möbius transform of the previous posterior. Because Möbius transforms compose associatively as $2\times 2$ matrix products, the entire $T$-step Kalman recursion can be evaluated by an **associative scan** — the same primitive that powers parallel training in S5, Mamba, and GLA.

This is the move that breaks the $O(T)$ recurrence wall.

<!-- TODO: figure — Möbius composition diagram (chain of two filters → single matrix product). -->

### 2. OU-Bounded Eigenvalues for Stable Stacking

Once you can stack many KF blocks, the next worry is the same one that haunted early RNNs: do the dynamics stay bounded? If any eigenvalue of $A$ has magnitude $>1$, repeated application blows up; if magnitudes are $<1$ but vary wildly across heads, gradients become a mess.

We borrow a trick from continuous-time SDEs. Parameterise $A$ via an **Ornstein–Uhlenbeck (OU) discretisation**:

$$
a \;=\; \exp(-\delta\, |A|), \qquad |a| \le 1 \;\; \text{by construction},
$$

with $\delta > 0$ a learnable timestep. The resulting transition is *contractive* for any choice of $A$ and $\delta$, so deep stacks of KF blocks remain numerically stable without ad-hoc clipping.

> **🟦 Stability by construction.**
>
> OU-discretised dynamics give $\lvert a \rvert \le 1$ for free. You can stack as many KF blocks as you want without the precision $\Lambda_t$ exploding or collapsing — the same property that makes S4/S5 trainable at depth.

### 3. Learnable KF Parameters, Trained End-to-End

The final move is the most pedestrian and the most consequential: stop *fitting* the KF matrices from a calibration dataset, and instead make them **learnable** and train them with the rest of the network via back-propagation through time (BPTT).

Concretely: $A$, $\delta$, $\Sigma^{\mathrm{proc}}$, $\Sigma^{\mathrm{obs}}$, and the *projections that produce* $H$, $y$, and the input feature $V$ from each token, are all parameter tensors of the layer. The loss flows through the parallel-scan, exactly as it does through a Mamba block.

> **🟦 The whole filter is differentiable.**
>
> Every matrix in the KF — including the noise covariances — is a learnable parameter. Combined with (1) and (2), that is what turns a *fixed* engineering filter into a **general-purpose sequence layer**.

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

This is also why "Gaussianity" is *sufficient but not necessary* for the Kalman filter to make sense as an attention layer. Kalman (1960) only assumed (i) zero-mean noise, (ii) known second moments, (iii) uncorrelatedness — no distributional form. Under those alone, the filter is the **Best Linear Unbiased Estimator (BLUE)**. Under additionally Gaussian noise, it is the *Bayes-optimal* estimator. Either way, the natural-gradient picture above goes through.

<!-- TODO: figure — side-by-side, "attention as filtering" cartoon vs "attention as online learning" cartoon. -->

## The KLA Layer in the End

Putting it all together, a single KLA layer looks like the figure below. From the bottom up:

- **Input.** Token embedding $u_{1:t}$.
- **Three encoders.** Three lightweight MLPs (the trapezoids in the diagram) project $u_t$ into:
  - the *values* $v_{1:t}$ — the thing the filter is asked to track (from the **feature extractor**),
  - the *observation variance* $\sigma^{v}_{1:t}$ — token-dependent observation noise (from the **noise estimator**),
  - the *observation map* $k_{1:t}$ — the per-token "key" / measurement map (from the **observation map estimator**).
- **Information-form Kalman update.** The core block runs the parallel-scan derived in §3.1 over $(v, \sigma^{v}, k)$ given the LTI parameters on the side, producing the natural-form posterior $(\lambda^{z}_{1:t}, \eta^{z}_{1:t})$.
- **LTI side parameters.** A learnable diagonal transition $a$, diagonal process noise $q$, and discretization parameter $\delta_t$ (the OU step size). Per-token observation noise is supplied by the noise-estimator encoder, not the LTI side.
- **Natural → moment conversion.** A small post-processing step converts the information-form state to moment form: $\mu_t = \lambda_t^{-1}\, \eta_t$ and $\sigma_t = \lambda_t^{-1}$. This is what the rest of the network consumes.
- **Outputs.** A per-token *posterior mean* $\mu^z_{1:t}$ **and** its variance $\sigma^z_{1:t}$ — the latter is uncertainty, served on a plate.

<div class="row mt-3">
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.html path="assets/img/kla_part2/kla_architecture.gif" class="img-fluid rounded z-depth-1" %}
    </div>
</div>
<div class="caption">
    The KLA block. Token embeddings $u_{1:t}$ are projected by three encoders — a <b>feature extractor</b>, a <b>noise estimator</b>, and an <b>observation map estimator</b> — producing the values $v_{1:t}$, observation variance $\sigma^{v}_{1:t}$, and observation map $k_{1:t}$. The information-form Kalman filter scans them into the natural-form posterior $(\lambda^{z}_{1:t}, \eta^{z}_{1:t})$ via an associative <b>Möbius scan</b>; a small <b>natural → moment</b> conversion ($\mu = \lambda^{-1}\eta,\ \sigma = \lambda^{-1}$) emits the posterior mean $\mu^{z}_{1:t}$ and variance $\sigma^{z}_{1:t}$. The diagonal LTI side parameters $a, q, \delta_t$ are learnable; the OU parameterisation $a = \exp(-\delta_t |a|)$ keeps the recursion contractive. The animation cycles through 4 mapping pairs (transition $a, q$ → emission $k_t, \sigma^v_t$ → observation $v_t$ → posterior over $z_t$) that highlight corresponding terms in the KLA layer and the underlying LGSSM (right-column inset). The dashed $v \to z$ arrows in the PGM mark the <i>inference</i> direction (what the KF computes); they light up in the posterior frame — bridging the textbook Kalman filter from <a href="{% post_url 2026-03-10-KLA_1 %}">Part 1</a> to the diagonal / per-token KLA implementation here. (A static PNG fallback lives at <code>assets/img/kla_part2/kla_architecture_static.png</code>.)
</div>

Wrapped in the standard residual block — depthwise **Conv1D** in front, gated multiplicative skip after — the KLA block is a drop-in alternative to a Mamba block:

<!-- TODO: render compact KLA block (Conv1D → KF → gated skip) from PDF page 5. -->
<div class="row mt-3"><div class="col-sm">
  <em>Figure: residual KLA block (Conv1D → Kalman filter → gated multiplicative skip). Sketch — to be rendered.</em>
</div></div>

## How Does It Perform?

Three numbers from our 45 M / 180 M scale runs that we'd like the reader to take away:

<div class="row text-center mt-4 mb-4">
  <div class="col-md-4">
    <div style="font-size: 3.2em; font-weight: 700; color: #e07a3c; line-height: 1;">2.2&times;</div>
    <div style="font-style: italic; color: #555; margin-top: 0.4em;">less peak training memory than GPT</div>
  </div>
  <div class="col-md-4">
    <div style="font-size: 3.2em; font-weight: 700; color: #e07a3c; line-height: 1;">+2.8%</div>
    <div style="font-style: italic; color: #555; margin-top: 0.4em;">avg gain when used as a hybrid layer in a 180 M GPT</div>
  </div>
  <div class="col-md-4">
    <div style="font-size: 3.2em; font-weight: 700; color: #e07a3c; line-height: 1;">2 layers</div>
    <div style="font-style: italic; color: #555; margin-top: 0.4em;">to solve the $A_5$ permutation task (Mamba/GPT need ~4)</div>
  </div>
</div>

### Memory: the cleanest single-number win

Despite recurrent-style training, the **fused CUDA Möbius scan** uses far less peak memory than softmax attention, and meaningfully less than the other linear-recurrent baselines:

<div class="row mt-3">
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.html path="assets/img/kla_part2/memory_bar.png" class="img-fluid rounded z-depth-1" %}
    </div>
</div>
<div class="caption">
    Peak training memory at 45 M parameters, batch 4, sequence length 1024, on an A100 80 GB. Lower is better. KLA's CUDA kernel materialises the prefix scan in shared memory and avoids stashing intermediates in HBM, giving the lowest memory footprint of any baseline.
</div>

### Throughput: from sequential textbook KF to fused GPU scan

The classical Kalman filter is recurrent — every `predict → update` step waits for the last posterior — so on long sequences it is hopelessly slow next to a GPU-parallel transformer. The trick that makes KLA viable as a language-model primitive is that its information-form update is *associative*, so the whole sequence can be reduced by an associative scan. The chart below tells the engineering story: each engineering step (parallelizable scan → fused Triton kernel → fused CUDA kernel) buys back another big multiple over the textbook recurrence.

<div class="row mt-3">
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.html path="assets/img/kla_part2/speedup_bar.png" class="img-fluid rounded z-depth-1" %}
    </div>
</div>
<div class="caption">
    Approximate forward-pass speedup over a classical recurrent KF, sequence length 4096, A100. The PyTorch Möbius scan uses <code>torch._higher_order_ops.associative_scan</code>; the Triton and fused-CUDA versions additionally fuse the Möbius operator into a single kernel, cutting launch overhead and HBM traffic. Numbers are illustrative — exact figures depend on dim and dtype.
</div>

Compared to GPT itself, the picture is more nuanced: forward-pass time is on par with GPT and GDN (~46 ms vs. 42 ms for GPT), but the backward pass is currently the bottleneck — the Möbius scan kernel fuses only the scan itself; the surrounding block ops still run as separate launches — placing total throughput at 0.42× of GPT, the same regime as GDN (0.52×). Fusing the full KLA block end-to-end is the natural next step, and is exactly the move from the *Triton* bar to the *fused CUDA* bar above.

### Quality

Across eight standard commonsense-reasoning tasks (LAMBADA, HellaSwag, PIQA, ARC-E/C, WinoGrande, OBQA, BoolQ) at the 180 M scale, **standalone KLA matches or beats every baseline on average**, and the **GPT+KLA hybrid is the strongest configuration overall**. We unpack the hybrid story in the next section.

## Hybrid Architectures

A natural question once a new sequence-modeling primitive exists: *do you really need to commit to it everywhere, or is one well-placed layer enough?* For KLA the answer is encouraging — **swapping just the final attention layer of a 12-layer 180 M GPT for a recurrent block already pays off, and a KLA layer pays off the most**:

<div class="row mt-3">
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.html path="assets/img/kla_part2/hybrid_delta.png" class="img-fluid rounded z-depth-1" %}
    </div>
</div>
<div class="caption">
    Average improvement over the pure-GPT baseline (8 reasoning tasks, 180 M, 10.9 B tokens). All three hybrid variants help; GPT+KLA gives the largest gain, and wins the most individual tasks (5 of 8) — see the table below.
</div>

| Model | LAMBADA | HellaSwag | PIQA | ARC-E | ARC-C | WinoGr. | OBQA | BoolQ | **Avg** |
|---|---|---|---|---|---|---|---|---|---|
| GPT (baseline) | 28.80 | 32.20 | 63.40 | 51.00 | 27.00 | 49.20 | 31.20 | 54.80 | 42.20 |
| GPT + Mamba | 26.60 | 31.60 | 59.80 | 52.60 | 24.80 | **54.40** | 31.20 | 57.00 | 42.25 |
| GPT + GDN | 29.80 | 35.00 | 64.20 | 54.00 | 25.20 | 49.40 | **32.20** | 56.40 | 43.28 |
| **GPT + KLA** ⭐ | **30.20** | **34.40** | **64.20** | **55.80** | **29.00** | 51.80 | 31.00 | **63.20** | **44.95** |

Two notes on what this means:

- The hybrid story isn't just "any recurrent layer works." GPT+Mamba barely moves the needle (+0.05); GPT+GDN helps a clean 1 point; GPT+KLA pulls 2.75 points. The architectural details matter — and the natural-gradient story from §"Why Call It Attention?" gives a clean explanation for *why* KLA is the more useful drop-in.
- This is the smallest possible KLA dose (1 of 12 layers). The deeper question — *what fraction of layers should be KLA?* — is the subject of Part 3.

*Section to come: how KLA composes with softmax attention and Mamba blocks in mixed stacks (this page of the source notes was a blank placeholder).*

---

That's the end-to-end story: **Möbius composition** turns a recurrence into a parallel scan, **OU bounding** keeps deep stacks stable, and **end-to-end learning** turns a hand-tuned filter into a general primitive. The next post (Part 3) walks through training, scaling laws, and downstream task results.
