# Network of Theseus × Particle Sliders — Leaderboard

Formulation pin: **particlegan 0.16.2 + pin-removed particle-sliders-core**
(package reports 0.16.0; core from `HyperGAN/particle-sliders` main @ `53bb63a2`),
preset `unified_v17`, env `/tmp/pgan-libs162-fixed` on pop-os. Arm B budget:
**3,000 steps**, batch 32. Arm A budget: **1,000 regression steps**, lr 3e-3.
Primary metric: **held-out paired_mse** (lower is better). Secondary gate:
pair_id_accuracy. Full statement: `PROBLEM.md`.

**All founding entries are single-seed (20261204) and UNVERIFIED.** Claims
require 3 seeds (PROBLEM.md).

## Stage 1 — block 1: attention → MLP mixer (founding, 2026-12-05)

| arm | aligner | paired_mse | pair_id | paired_cos | pooled | steps | wall | status |
|---|---|---|---|---|---|---|---|---|
| 0 | none (raw transplant) | 0.1492 | 0.577 | 0.9648 | 0.02543 | — | — | damage baseline |
| **A** | **representational-similarity regression (the paper's arm)** | **0.00658** | **0.973** | 0.9984 | 0.00009 | 1,000 | 6 s | 🏆 **stage-1 leader** |
| B | particle slider + ParticleGAN (ours) | 0.1173 | 0.593 | 0.9724 | 0.00465 | 3,000 | 3,103 s | beats raw, not A |

**Bar check (stage 1, single seed): NOT MET.** Arm B does not beat Arm A at the
first stage attempted. Arm B improved monotonically through the budget
(0.1779 @750 → 0.1574 @1500 → 0.1401 @2250 → 0.1173 @3000) and was **still
improving at budget end** — recorded as not converged, not extended (frozen
budget rule). Final losses g 11.360 / d 0.161 (d_pen 0.021); slider trainable
params 2,592 vs the fitted module's 17,444.

**References:** guide vs itself 0.0 by construction · swap diagnostic
paired_mse 2.0195 @ pooled 0.0 (the pooled-metric tripwire behaves).

## Stages 2–3

Not yet run. Stage 2 (block 2 → mixer) and stage 3 (block 1 → looped mixer)
run on Mikkel's word from the main chat, per the lane's standing pattern. The
open question the founding leaves: Arm A fits each module against *local*
block outputs while Arm B optimises the *global* paired response — whether
that ordering survives compounding replacements (stages 2–3) and 3-seed
confirmation is exactly what the lane exists to measure.
