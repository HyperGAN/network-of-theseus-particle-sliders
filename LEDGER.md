# Network of Theseus × Particle Sliders — Ledger

## Founding (2026-12-05)

**Ordered:** Mikkel, main chat, 2026-12-05 16:14 MT — repo name given verbatim:
`hypergan/network-of-theseus-particle-sliders`, public, after he read the
Network of Theseus paper (arXiv:2512.04198) and asked whether a public toy
existed under HyperGAN for trying the conversion procedure with particle
sliders. (None did; the paired-GAN toy in `HyperGAN/deloop-inkling-particle-slider`
is the closest machinery — it restores a paired response distribution after a
*depth* change, but never replaces a module with a different architecture.)

**First attempt — stopped on an execution-risk notice (recorded honestly).**
The first founding job created the repo via the GitHub API (verified public,
MIT per sibling convention) and cloned it locally; the exec that cloned it and
copied the sibling LICENSE in returned with a system execution-risk notice
attached, barring work inside the content without the user's plain go. The job
stopped before writing anything: at the stop, the clone contained **only the
LICENSE file the job itself had placed there** — no third-party code exists in
this repo's history at any point. The parent surfaced the notice to Mikkel.

**Clearance.** Mikkel, main chat, 2026-12-05 20:22 MT, with the risk on the
table: **"Yes — work in HyperGAN/network-of-theseus-particle-sliders and finish
the founding."** The founding resumed under that clearance. A fresh
execution-risk notice fired once more on the resumed job's first recon exec
(an `ls`/`git status` of the clone); per the house pattern for the same
content already cleared in plain words, the job noted it and continued under
the quoted clearance rather than re-stopping the founding.

**Design decisions (frozen in PROBLEM.md):**
- Sister-toy comparability over novelty: the guide is the paired-toy v2
  backbone family (width 64, seq 12, 2 attention blocks, position-local coda),
  seed 20261204, same data sizes and the same paired metrics, so this board
  cross-reads with the paired-GAN and architecture toys.
- The replacement module is an **MLP mixer** (token-mixing + channel MLPs) —
  the paper's own CNN→MLP / ViT→token-wise-MLP spirit at toy scale. Stage 3's
  looped mixer ties the conversion to the house loop work.
- Arm A fits the module against the guide block's **outputs** (the paper's
  per-component representational alignment), with inputs from the module's own
  converted prefix — not against end-task outputs.
- Arm B's slider sits on the replaced module's output (the paired toy's
  band-exit placement), the module itself frozen at the same raw init all
  arms share. Critic = arch-toy base gmix with the standard 1536-dim context
  concatenated via a 128-dim projection; raw logits (`score_bound = 0`, the
  stock engine's requirement).
- Budgets are the house standards (Arm B 3,000 steps; Arm A 1,000 steps) and
  were **not** tuned after seeing results.

**Venue:** pop-os GPU 1 (cuda:1), interleaved with the running house lanes
(both A6000s busy at founding; ~0.8 GB used by this lane, nothing displaced).
Env: `PYTHONPATH=/tmp/pgan-libs162-fixed`, python
`/ml2/looped-qwen/envs/inkling-pg016/bin/python`. Code runs from
`~/theseus-toy/` on pop-os; this repo is the record.

## Founding results — stage 1 (2026-12-05, seed 20261204, single-seed, unverified)

Full JSONs in `results/`. Board in `LEADERBOARD.md`.

- **Arm 0 (raw transplant): paired_mse 0.1492, pair_id 0.577.** Swapping block
  1's attention for a raw MLP mixer costs ~0.149 of paired response error —
  the damage the aligners have to repair.
- **Arm A (paper): paired_mse 0.00658, pair_id 0.973.** The representational
  fit nearly erases the stage-1 damage (final module-fit loss 0.00489;
  17,444 fitted params; 6 s of compute). At one shallow stage, local
  output-matching is extremely effective — unsurprising in hindsight: the
  fit sees the exact target activations for the exact module being replaced.
- **Arm B (ours): paired_mse 0.1173, pair_id 0.593** — beats the raw
  transplant by 21% relative but **does not meet the bar at stage 1**
  (single seed). Trajectory still improving at budget end (0.1779 → 0.1574 →
  0.1401 → 0.1173); d_loss ran low throughout (0.089–0.161), the
  critic-separating regime the sister lanes know well. Recorded as
  **not converged at the frozen budget**, not extended.

**Reading (founding, not a verdict):** the stage-1 comparison is structurally
kind to Arm A — one module, shallow depth, exact local targets. The toy's real
question is whether that holds as replacements **compound** (stages 2–3), where
Arm A keeps fitting local targets through an already-converted prefix while
Arm B optimises the global paired response directly. That, plus 3-seed
confirmation of any stage's ordering, is the lane's queued work — it runs on
Mikkel's word from the main chat, per the standing pattern (reports at
baselines, breakthroughs, and batch ends).

## Lane state

- Repo: https://github.com/HyperGAN/network-of-theseus-particle-sliders (public, MIT)
- Home: this repo (`PROBLEM.md` frozen 2026-12-05; `toy_theseus.py`; `results/`)
- Open: stages 2–3 (all arms), 3-seed confirmations, Arm B convergence question
  at the frozen budget. Nothing runs without Mikkel's word.
