# Network of Theseus × Particle Sliders — Problem Statement

**Status: FROZEN at founding, 2026-12-05** (Mikkel's order, main chat 2026-12-05 16:14 MT; founding resumed under his clearance 2026-12-05 20:22 MT).
Changes require a LEDGER entry naming the change; moving the metric, budget, stages, arms, or formulation pin requires Mikkel's go via the main chat.

## The question

*Network of Theseus* (Subramaniam et al., arXiv:2512.04198) converts a trained
**guide** network into a different architecture **part by part**: each component
is swapped for a target-architecture module and the replacement is **aligned** to
the guide component it replaces, via representational similarity, so the
network's function survives the transplant.

This toy asks whether the house transplant aligner should be a **particle
slider** instead:

> At each conversion stage, does a **ParticleGAN-trained particle slider** on the
> replacement module restore the guide's paired per-input response distribution
> better than the paper's **representational-similarity fit** of the module
> itself?

## Frozen setup

Backbone and data deliberately mirror the sister house toys (paired-GAN toy /
architecture toy, `toy_pgan` v2 family) so numbers cross-read:

- **Guide (frozen, seed 20261204):** token embedding (vocab 48, width 64) +
  positional embedding → **band of 2 attention blocks** (AttnBlock: LN →
  self-attention → residual → LN → MLP → residual) → position-local coda block
  (LN + MLP, no attention). All frozen, `requires_grad=False`.
- **Guide response** `y_t` = coda output of the intact guide, per input. This is
  the target distribution: paired, per input.
- **Data:** random token sequences, length 12, ids in [3, 48). **256 train /
  128 held-out**, disjoint, generator seed 20261205 (backbone seed + 1, the
  sister-toy convention).
- **Replacement module — MLP mixer block:** LN → token-mixing MLP across the
  sequence axis (Linear 12→24, GELU, Linear 24→12) → residual → LN →
  channel MLP (64→128→64, GELU) → residual. Same (B, 12, 64) interface as the
  attention block it replaces. Raw init is seeded identically for every arm
  (seed 20261204 + 1000·stage + 7): arms A and B align **the same raw module**
  arm 0 ships.

## Stages (progressive; everything not replaced stays frozen)

| stage | configuration | module replaced at this stage |
|---|---|---|
| 0 (guide) | [Attn, Attn] | — |
| 1 | [Mixer, Attn] | block 1: attention → MLP mixer |
| 2 | [Mixer, Mixer] | block 2: attention → MLP mixer |
| 3 | [Loop(Mixer)×3, Mixer] | block 1: mixer → looped mixer (shared weights, 3 passes) |

**Progression rule:** stages are cumulative and **arm-consistent** — stage k
starts from stage k−1's configuration *with that arm's own earlier alignments
in place*. Only the module replaced at stage k is aligned at stage k; earlier
modules keep their alignment untouched. Stage 3's replacement of block 1
supersedes block 1's stage-1 alignment with a fresh one (the stage-1 alignment
belonged to the module being replaced).

## Arms (per stage)

- **Arm 0 — no alignment.** The raw transplant, exactly as initialised. Defines
  the damage each stage does before any aligner runs.
- **Arm A — the paper's arm (baseline comparator).** Representational-similarity
  alignment: the replacement module's own parameters are fit by regression
  (Adam, MSE) so its output matches the **guide's corresponding block output**
  on the same train inputs — module input taken from the module's own converted
  prefix, target from the guide's prefix, per input. Budget: **1,000 steps**,
  batch 32 sequences, lr 3e-3. Regression lives here and in diagnostics only —
  it is the paper's method, run as the comparator.
- **Arm B — ours.** The replacement module stays **frozen at raw init**; a
  **particle slider** on its output (`out + slider.delta(out)`, house geometry:
  shared bank 128×4, rank 8, alpha 8, zero-init up) is trained with the stock
  production core to match the guide's paired response distribution.
  - Engine: `particle_sliders.engine.ConditionalParticleGAN`, preset
    **`unified_v20`**, `optimizer_dense_profile="recipe"`, ParticleGAN and core **0.18.1**.
    Earlier leaderboard results used Unified v17 and remain a separate comparison.
  - Critic: arch-toy base gmix (global mix → 8 tokens × width 48 → 1 set block,
    4 heads → mean+max pool → raw logits, `score_bound = 0`) with the standard
    context concatenated through a 128-dim projection.
  - Rows = whole sequences. Payload = the replaced module's input state
    [12, 64] under the converted prefix; target = guide response [1, 768];
    neutral = converted response with this stage's slider bypassed;
    condition = per-position [token embedding, payload] flattened (1536-dim).
  - Budget: **3,000 steps**, batch 32, seed 20261204.

## House rule (hard)

Arm B trains with **ParticleGAN only** — no MSE/KL/cosine *training* loss
anywhere inside the slider arm. Regression appears only in Arm A (the paper's
baseline method) and as evaluation diagnostics. Hand-rolled GAN loops are
forbidden; all adversarial training goes through the production core.

## Metrics

- **Primary: held-out `paired_mse`** — mean ‖y_g − y_t‖² per position, the
  converted network's full response against *its own input's* guide response.
  Lower is better.
- **Secondary gate: `pair_id_accuracy`** — fraction of held-out positions whose
  paired guide response is nearest (MSE) among 8 candidates: its own + the 7
  whose **guide band-exit states** are closest (neutral-nearest rivals, the
  sister-toy construction; random rivals saturate and are banned).
- **Diagnostics (never the hill):** paired_cosine, pooled mean/std distance,
  swap diagnostic (another input's guide response: pooled-perfect,
  pair-destroyed — a leaderboard that ranks it well is broken).
- Every entry records: stage, arm, seed, steps, wall-clock, final losses where
  applicable, trainable-parameter count.

## The bar

- **Arm B beats Arm A on held-out paired_mse at the final stage attempted.**
- Any claim requires **3 seeds** (20261204/05/06). Single-seed entries are
  marked **single-seed, unverified** on the leaderboard — founding entries
  included.

## Scope

- Research only, pop-os only. No Framework / :8300 seat contact, no installs
  beyond the already-provisioned `/tmp/pgan-libs162-fixed` layer, no spend.
- pop-os GPUs are shared with the sister lanes: check `nvidia-smi` first,
  interleave, never displace or kill another lane's work; flag contention
  instead of fighting.
- Out of scope: changing the guide, the data, the mixer form, or the stage
  list (all frozen above); tuning Arm A's budget to make the comparison come
  out either way; any non-toy (production) network.
