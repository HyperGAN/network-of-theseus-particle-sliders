# Network of Theseus × Particle Sliders

A public toy problem: **is a particle slider a better transplant aligner than
representational similarity?**

[Network of Theseus](https://arxiv.org/abs/2512.04198) (Subramaniam et al.,
2025) converts a trained guide network into a different architecture
**part by part** — each component is swapped for a target-architecture module
and the replacement is aligned to the guide component it replaces via
representational similarity, so the network's function survives the transplant.

This toy freezes that procedure on a small backbone and swaps in a second
aligner: a **particle slider** — a routed-particle adapter trained with
**ParticleGAN** (adversarial distribution matching, production core) — riding
on the frozen replacement module. At every conversion stage, three arms run:

| arm | aligner |
|---|---|
| **0** | none — the raw transplant (the damage baseline) |
| **A** | the paper's arm: regression-fit the new module's own weights to the guide block's outputs (representational similarity) |
| **B** | ours: the module stays frozen at raw init; a particle slider on its output is trained with stock `ConditionalParticleGAN` (`unified_v17`) to match the guide's paired per-input response distribution |

Metric: held-out **paired_mse** (primary) and **pair_id** of the converted
network's response against its own input's guide response. The bar: **Arm B
beats Arm A at the final stage attempted** (3 seeds for any claim).

The full frozen statement — setup, stages, arms, budgets, scope — is in
[`PROBLEM.md`](PROBLEM.md). Results live in [`LEADERBOARD.md`](LEADERBOARD.md);
the founding and decision record is in [`LEDGER.md`](LEDGER.md).

## House-toy family

This toy deliberately mirrors the backbone, data, and metrics of its sister
house toys — the paired-GAN toy and the particle-slider architecture toy
(width 64, seq 12, seed 20261204, same paired metrics) — so numbers cross-read
across lanes. House rule, enforced in the code: Arm B trains with ParticleGAN
only; regression appears solely in Arm A (the paper's method, as comparator)
and in evaluation diagnostics.

## How to run

Venue: pop-os (shared A6000s — check `nvidia-smi`, interleave, never displace
another lane). Environment: the production layer `/tmp/pgan-libs162-fixed`
(particlegan 0.16.2 + pin-removed particle-sliders-core) on the inkling env
python:

```bash
scp toy_theseus.py pop-os:~/theseus-toy/
ssh pop-os 'cd ~/theseus-toy && PYTHONPATH=/tmp/pgan-libs162-fixed \
  /ml2/looped-qwen/envs/inkling-pg016/bin/python toy_theseus.py \
  --through 1 --arms 0,A,B --device cuda:1 --outdir results'
```

- `--through N` runs stages 1..N per arm, arm-consistently (each arm replays
  from the guide; arms never share state).
- `--steps` sets Arm B's ParticleGAN budget (frozen: 3000); `--fit-steps`
  sets Arm A's regression budget (frozen: 1000).
- Results land as `results/stage{k}_arm{0,A,B}.json` plus `references.json`.

MIT © 2026 HyperGAN — see `LICENSE`.
