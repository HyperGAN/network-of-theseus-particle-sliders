"""Network of Theseus x particle sliders — the founding toy.

Question (PROBLEM.md, frozen): when a guide network's component is
replaced part-by-part with a different architecture (the Network of
Theseus procedure, arXiv:2512.04198), which aligns the transplant
better — the paper's representational-similarity fit of the new
module's own weights (Arm A), or a ParticleGAN-trained particle
slider riding on the frozen raw module (Arm B)? Arm 0 is the raw
transplant: the damage before any aligner runs.

Backbone/data/metrics mirror the sister house toys (paired-GAN toy
toy_pgan v2 family) so numbers cross-read: width 64, seq 12, vocab
48, 256 train / 128 held-out, seed 20261204, held-out paired_mse +
pair_id (neutral-nearest rivals) as the metrics.

HOUSE RULE: Arm B trains ONLY through the production core
(particle_sliders.engine.ConditionalParticleGAN, preset unified_v20,
ParticleGAN and core 0.18.0). No MSE/KL/regression loss
exists anywhere in Arm B. Regression appears only in Arm A — the
paper's baseline method — and as evaluation diagnostics.

Run on pop-os:
  PYTHONPATH=/tmp/pgan-libs162-fixed \
  /ml2/looped-qwen/envs/inkling-pg016/bin/python toy_theseus.py \
      --through 1 --arms 0,A,B --outdir results
"""
from __future__ import annotations

import argparse, json, math, time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

SEED = 20261204
D = 64
VOCAB = 48
SEQ = 12
N_TRAIN = 256
N_HELDOUT = 128
RANK = 8
N_PARTICLES = 128
PARTICLE_DIM = 4
ALPHA = 8.0
COND_DIM = SEQ * 2 * D          # 1536: per-position [token emb, module input]
RESP_DIM = SEQ * D              # 768

STAGE_TARGET = {1: 0, 2: 1, 3: 0}        # which block each stage replaces
STAGE_MODULE = {1: "mixer", 2: "mixer", 3: "looped"}

# ---------------------------------------------------------------- backbone

class AttnBlock(nn.Module):
    """The guide's block (toy_pgan v2 form): LN -> attention -> MLP."""
    def __init__(self, d=D):
        super().__init__()
        self.ln1 = nn.LayerNorm(d); self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.attn_out = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d); self.fc1 = nn.Linear(d, 2 * d); self.fc2 = nn.Linear(2 * d, d)
        self.heads = 4

    def forward(self, h):
        B, S, _ = h.shape
        x = self.ln1(h)
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        def split(t): return t.view(B, S, self.heads, D // self.heads).transpose(1, 2)
        q, k, v = split(q), split(k), split(v)
        att = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(D // self.heads), dim=-1)
        h = h + self.attn_out((att @ v).transpose(1, 2).reshape(B, S, D))
        return h + self.fc2(F.gelu(self.fc1(self.ln2(h))))


class LocalBlock(nn.Module):
    """Position-local coda (no attention), as in the sister toys."""
    def __init__(self, d=D):
        super().__init__()
        self.ln = nn.LayerNorm(d); self.fc1 = nn.Linear(d, 2 * d); self.fc2 = nn.Linear(2 * d, d)

    def forward(self, h):
        return h + self.fc2(F.gelu(self.fc1(self.ln(h))))


class MixerBlock(nn.Module):
    """The replacement module: an MLP mixer in the attention block's
    interface. LN -> token-mixing MLP across the sequence axis ->
    residual -> LN -> channel MLP -> residual. No attention anywhere."""
    def __init__(self, d=D, seq=SEQ):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.mix1 = nn.Linear(seq, 2 * seq)
        self.mix2 = nn.Linear(2 * seq, seq)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, 2 * d)
        self.fc2 = nn.Linear(2 * d, d)

    def forward(self, h):  # (B, S, D)
        x = self.ln1(h).transpose(1, 2)                    # (B, D, S)
        x = self.mix2(F.gelu(self.mix1(x))).transpose(1, 2)
        h = h + x
        return h + self.fc2(F.gelu(self.fc1(self.ln2(h))))


class LoopedMixer(nn.Module):
    """Stage 3's module: the mixer applied 3x with shared weights."""
    def __init__(self, inner: MixerBlock, passes=3):
        super().__init__()
        self.inner = inner
        self.passes = passes

    def forward(self, h):
        for _ in range(self.passes):
            h = self.inner(h)
        return h


class Guide(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, D)
        self.pos = nn.Embedding(64, D)
        self.band = nn.ModuleList([AttnBlock(), AttnBlock()])
        self.coda = LocalBlock()


def harvest(seed=SEED):
    """Frozen guide + precomputed guide states for train/held-out."""
    torch.manual_seed(seed)
    net = Guide()
    for p in net.parameters():
        p.requires_grad_(False)
    net.eval()
    g = torch.Generator().manual_seed(seed + 1)

    def make(nseq):
        ids = torch.randint(3, VOCAB, (nseq, SEQ), generator=g)
        with torch.no_grad():
            tok = net.emb(ids)
            h0 = tok + net.pos(torch.arange(SEQ))[None]
            g1 = net.band[0](h0)
            g2 = net.band[1](g1)
            y_t = net.coda(g2)
        return {"ids": ids, "tok_emb": tok, "h0": h0, "g1": g1, "g2": g2, "y_t": y_t}

    return make(N_TRAIN), make(N_HELDOUT), net

# ---------------------------------------------------------------- slider

class ParticleSlider(nn.Module):
    """House geometry (paired-toy form): shared bank 128x4, rank-8
    routed projection, zero-init up. delta(h) lies in the rank-8
    column space of `up`."""
    def __init__(self):
        super().__init__()
        self.particles = nn.Parameter(torch.randn(N_PARTICLES, PARTICLE_DIM))
        self.down = nn.Linear(D, RANK, bias=False)
        self.router = nn.Linear(RANK, N_PARTICLES, bias=False)
        self.mix = nn.Linear(PARTICLE_DIM, RANK, bias=False)
        self.up = nn.Linear(RANK, D, bias=False)
        nn.init.zeros_(self.up.weight)

    def delta(self, h):
        z = self.down(h)
        w = torch.softmax(self.router(z), dim=-1)
        return (ALPHA / RANK) * self.up(self.mix(w @ self.particles))

    def forward(self, h):
        return h + self.delta(h)


class SliderNet(nn.Module):
    """backend.network for Arm B: ONLY the slider's trainables."""
    def __init__(self, slider: ParticleSlider):
        super().__init__()
        self.slider = slider

# ---------------------------------------------------------------- converted net

class ConvertedNet:
    """A stage configuration: 2 blocks + coda, with per-block sliders.
    Blocks are frozen except while Arm A fits the current stage's one."""
    def __init__(self, blocks, coda, sliders=None):
        self.blocks = list(blocks)
        self.coda = coda
        self.sliders = dict(sliders or {})

    def apply_block(self, i, h, skip_slider=None):
        out = self.blocks[i](h)
        if i in self.sliders and i != skip_slider:
            out = out + self.sliders[i].delta(out)
        return out

    def prefix(self, h0, upto):
        """Output of blocks[:upto] (the input the block `upto` sees)."""
        h = h0
        for i in range(upto):
            h = self.apply_block(i, h)
        return h

    def response(self, h0, skip_slider=None):
        h = h0
        for i in range(len(self.blocks)):
            h = self.apply_block(i, h, skip_slider=skip_slider)
        return self.coda(h)

    def downstream(self, idx, h):
        """blocks[idx+1:] + coda applied to a block output h."""
        for i in range(idx + 1, len(self.blocks)):
            h = self.apply_block(i, h)
        return self.coda(h)


def raw_module(stage):
    """The stage's replacement module, seeded identically for all arms."""
    torch.manual_seed(SEED + 1000 * stage + 7)
    if STAGE_MODULE[stage] == "mixer":
        return MixerBlock()
    inner = MixerBlock()
    return LoopedMixer(inner, passes=3)


def stage_state(prev: ConvertedNet, stage) -> ConvertedNet:
    """Swap in the stage's raw module (superseding any alignment the
    replaced block carried) on top of the previous stage's state."""
    idx = STAGE_TARGET[stage]
    blocks = list(prev.blocks)
    blocks[idx] = raw_module(stage)
    sliders = {i: s for i, s in prev.sliders.items() if i != idx}
    return ConvertedNet(blocks, prev.coda, sliders)

# ---------------------------------------------------------------- metrics

@torch.no_grad()
def evaluate_response(y_g, data):
    """Paired metrics of a converted response vs the guide's, held-out.
    Rivals for pair_id: the 7 guide responses whose guide band-exit
    states (g2) are nearest — the sister-toy construction."""
    y_t = data["y_t"]
    paired_mse = float(F.mse_loss(y_g, y_t))
    paired_cos = float(F.cosine_similarity(y_g.reshape(-1, D), y_t.reshape(-1, D), dim=-1).mean())
    flat_g = y_g.reshape(-1, D); flat_t = y_t.reshape(-1, D); flat_n = data["g2"].reshape(-1, D)
    dn = torch.cdist(flat_n, flat_n); dn.fill_diagonal_(float("inf"))
    nbrs = dn.topk(7, largest=False).indices
    cand_idx = torch.cat([torch.arange(flat_t.shape[0])[:, None], nbrs], dim=1)
    dmat = ((flat_g[:, None, :] - flat_t[cand_idx]) ** 2).mean(dim=-1)
    pair_id = float((dmat.argmin(dim=1) == 0).float().mean())
    pooled = float((flat_g.mean(0) - flat_t.mean(0)).pow(2).mean()
                   + (flat_g.std(0) - flat_t.std(0)).pow(2).mean())
    return {"paired_mse": paired_mse, "pair_id_accuracy": pair_id,
            "paired_cosine": paired_cos, "pooled_meanstd_dist": pooled}


@torch.no_grad()
def swap_diagnostic(data):
    y_t = data["y_t"]
    perm = torch.randperm(y_t.shape[0])
    return {"paired_mse": float(F.mse_loss(y_t[perm], y_t)), "pooled_meanstd_dist": 0.0,
            "note": "pooled-perfect, pair-destroyed: any pooled-primary leaderboard would rank this #1"}

# ---------------------------------------------------------------- critic (Arm B)

class _SetBlock(nn.Module):
    """Pre-norm self-attention + SiLU FFN block (core _SetBlock form,
    ported from the arch toy via the paired toy)."""
    def __init__(self, width, n_heads, ffn_mult=2.0):
        super().__init__()
        self.n_heads = int(n_heads)
        self.norm1 = nn.RMSNorm(width, eps=1e-3)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.norm2 = nn.RMSNorm(width, eps=1e-3)
        hidden = max(1, int(round(width * ffn_mult)))
        self.ffn = nn.Sequential(nn.Linear(width, hidden), nn.SiLU(), nn.Linear(hidden, width))

    def forward(self, h):
        bsz, seq, width = h.shape
        heads, dh = self.n_heads, width // self.n_heads
        q, k, v = self.qkv(self.norm1(h)).chunk(3, dim=-1)
        q = q.view(bsz, seq, heads, dh).transpose(1, 2)
        k = k.view(bsz, seq, heads, dh).transpose(1, 2)
        v = v.view(bsz, seq, heads, dh).transpose(1, 2)
        a = torch.softmax((q @ k.transpose(-2, -1)) / (dh ** 0.5), dim=-1).to(dtype=h.dtype) @ v
        h = h + self.out(a.transpose(1, 2).reshape(bsz, seq, width))
        return h + self.ffn(self.norm2(h))


def _xavier(module):
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


class GmixCondCritic(nn.Module):
    """Arch-toy base gmix critic with the standard context concatenated
    through a 128-dim projection: global mix -> 8 tokens x width 48 ->
    1 set block (4 heads) -> mean+max pool -> raw logits."""
    score_bound = 0

    def __init__(self, tokens=8, width=48):
        super().__init__()
        self.tokens, self.width = tokens, width
        self.cond_proj = nn.Linear(COND_DIM, 128)
        self.mix = nn.Linear(RESP_DIM + 128, tokens * width)
        self.pos = nn.Parameter(torch.zeros(1, tokens, width))
        nn.init.normal_(self.pos, std=0.02)
        self.block = _SetBlock(width, 4)
        self.out_norm = nn.RMSNorm(width, eps=1e-3)
        self.head = nn.Linear(2 * width, 1)
        _xavier(self)
        nn.init.normal_(self.mix.bias, std=0.02)

    def forward(self, response, condition):
        x = torch.cat([response, self.cond_proj(condition)], dim=-1)
        t = self.mix(x).view(-1, self.tokens, self.width) + self.pos
        t = self.block(t)
        mean = self.out_norm(t.mean(dim=1))
        peak = self.out_norm(t.amax(dim=1))
        return self.head(torch.cat((mean, peak), dim=-1)).squeeze(-1)

# ---------------------------------------------------------------- Arm B backend

@dataclass(frozen=True)
class ToyRow:
    payload: torch.Tensor   # module input state [SEQ, D]
    target: torch.Tensor    # [1, 768] guide response
    neutral: torch.Tensor   # [1, 768] converted response, this stage's slider bypassed


class TheseusResponse:
    """Engine backend: .network holds ONLY the slider; generated()
    recomputes the candidate response through the frozen converted
    network (raw module + slider + frozen downstream)."""
    def __init__(self, slider_net: SliderNet, state: ConvertedNet, idx: int):
        self.network = slider_net
        self.particles = slider_net.slider.particles
        self._state = state
        self._idx = idx

    def generated(self, prepared: ToyRow):
        h = prepared.payload.unsqueeze(0)                       # (1, S, D)
        m = self._state.blocks[self._idx](h)
        m = m + self.network.slider.delta(m)
        y = self._state.downstream(self._idx, m)
        return y.reshape(1, -1)

    def metadata(self):
        return dict(protocol="network-of-theseus-toy-v1", response_domain="continuous_vector",
                    response_shape=[1, RESP_DIM], generator_arm="particle_slider_on_transplant",
                    frozen_backbone=True)

# ---------------------------------------------------------------- arms

def _to_device(state: ConvertedNet, device):
    dev = torch.device(device)
    state.blocks = [b.to(dev) for b in state.blocks]
    state.coda = state.coda.to(dev)
    state.sliders = {i: s.to(dev) for i, s in state.sliders.items()}
    return dev


def _pkg_version(name):
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return "unknown"


def run_arm_a(state: ConvertedNet, stage, train, heldout, fit_steps=1000, lr=3e-3, device="cpu"):
    """The paper's arm: regression-fit the replacement module's own
    weights so its output matches the guide block's output, per input.
    Module input from the converted prefix; target from the guide's."""
    idx = STAGE_TARGET[stage]
    _to_device(state, device)
    module = state.blocks[idx]
    for p in module.parameters():
        p.requires_grad_(True)
    with torch.no_grad():
        prefix_in = state.prefix(train["h0"].to(device), idx)
        target_out = (train["g1"] if idx == 0 else train["g2"]).to(device)
    torch.manual_seed(SEED + 2000 * stage + 7)
    opt = torch.optim.Adam(module.parameters(), lr=lr)
    gtr = torch.Generator().manual_seed(SEED + 2000 * stage + 11)
    n = prefix_in.shape[0]
    t0 = time.time()
    last = None
    for step in range(1, fit_steps + 1):
        sel = torch.randint(0, n, (32,), generator=gtr).to(device)
        loss = F.mse_loss(module(prefix_in[sel]), target_out[sel])
        opt.zero_grad(); loss.backward(); opt.step()
        last = float(loss)
    for p in module.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        y_g = state.response(heldout["h0"].to(device))
    metrics = evaluate_response(y_g.cpu(), heldout)
    metrics.update({"arm": "A", "method": "representational_similarity_regression",
                    "fit_steps": fit_steps, "lr": lr, "final_fit_loss": last,
                    "trainable_params": sum(p.numel() for p in module.parameters()),
                    "wall_seconds": round(time.time() - t0, 2)})
    return metrics


def run_arm_b(state: ConvertedNet, stage, train, heldout, steps=3000,
              eval_at=(750, 1500, 2250, 3000), device="cuda:1"):
    """Ours: the raw module stays frozen; a particle slider on its
    output is trained by the stock ConditionalParticleGAN to match
    the guide's paired response distribution."""
    from particle_sliders.engine import ConditionalParticleGAN, DEFAULT_PRESET
    idx = STAGE_TARGET[stage]
    dev = _to_device(state, device)
    torch.manual_seed(SEED + 3000 * stage + 7)
    slider = ParticleSlider().to(dev)
    slider_net = SliderNet(slider).to(dev)
    train_d = {k: v.to(dev) for k, v in train.items() if isinstance(v, torch.Tensor)}
    held_d = {k: v.to(dev) for k, v in heldout.items() if isinstance(v, torch.Tensor)}
    with torch.no_grad():
        payload = state.prefix(train_d["h0"], idx)
        neutral = state.response(train_d["h0"])          # no slider at idx yet
    rows, conds = [], []
    for i in range(train_d["h0"].shape[0]):
        rows.append(ToyRow(payload=payload[i].clone(),
                           target=train_d["y_t"][i].reshape(1, -1).clone(),
                           neutral=neutral[i].reshape(1, -1).clone()))
        conds.append(torch.cat([train_d["tok_emb"][i], payload[i]], dim=-1).reshape(-1))
    conds = torch.stack(conds).float()
    backend = TheseusResponse(slider_net, state, idx)
    critic = GmixCondCritic().to(dev)
    game = ConditionalParticleGAN(
        backend, rows, critic, conditions=conds, particles=backend.particles,
        preset=DEFAULT_PRESET, optimizer_dense_profile="recipe",
        response_domain="continuous_vector", penalty_input_domain="continuous",
        total_steps=steps, seed=SEED + 3000 * stage, batch_size=32,
        recipe_overrides={})
    state.sliders[idx] = slider
    evals, last = {}, None
    t0 = time.time()
    for s in range(1, steps + 1):
        last = game.step()
        if s in eval_at:
            with torch.no_grad():
                m = evaluate_response(state.response(held_d["h0"]).cpu(), heldout)
            m["losses"] = {k: float(last[k]) for k in ("d_loss", "g_loss") if k in last}
            evals[s] = m
            print(f"  [stage{stage} armB] step {s}: paired_mse {m['paired_mse']:.4f} "
                  f"pair_id {m['pair_id_accuracy']:.3f} d_loss {m['losses'].get('d_loss', float('nan')):.3f}",
                  flush=True)
    with torch.no_grad():
        metrics = evaluate_response(state.response(held_d["h0"]).cpu(), heldout)
    metrics.update({"arm": "B", "method": "particle_slider_particlegan",
                    "engine": "ConditionalParticleGAN", "preset": game.recipe.name,
                    "pg_version": _pkg_version("particlegan"),
                    "core_version": _pkg_version("particle-sliders-core"),
                    "steps": steps, "batch_size": 32,
                    "trainable_params": sum(p.numel() for p in slider_net.parameters()),
                    "final_losses": {k: float(last[k]) for k in ("g_loss", "d_loss", "g_adv", "d_adv", "d_pen") if k in last},
                    "wall_seconds": round(time.time() - t0, 2),
                    "eval_at": {str(k): v for k, v in evals.items()}})
    return metrics


def run_arm_0(state: ConvertedNet, stage, heldout, device="cpu"):
    _to_device(state, device)
    with torch.no_grad():
        y_g = state.response(heldout["h0"].to(device))
    metrics = evaluate_response(y_g.cpu(), heldout)
    metrics.update({"arm": "0", "method": "no_alignment_raw_transplant", "trainable_params": 0})
    return metrics

# ---------------------------------------------------------------- driver

def run_arm(arm, upto_stage, steps, fit_steps, device, outdir):
    """One arm's arm-consistent progression, guide -> stage `upto_stage`,
    saving a JSON per stage. Each arm replays from the guide: arms never
    share state."""
    train, heldout, net = harvest()
    state = ConvertedNet([net.band[0], net.band[1]], net.coda)
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    for stage in range(1, upto_stage + 1):
        state = stage_state(state, stage)
        if arm == "0":
            m = run_arm_0(state, stage, heldout, device=device)
        elif arm == "A":
            m = run_arm_a(state, stage, train, heldout, fit_steps=fit_steps, device=device)
        else:
            m = run_arm_b(state, stage, train, heldout, steps=steps, device=device)
        m.update({"stage": stage, "seed": SEED, "stage_module": STAGE_MODULE[stage],
                  "stage_target_block": STAGE_TARGET[stage] + 1})
        p = outdir / f"stage{stage}_arm{arm}.json"
        p.write_text(json.dumps(m, indent=2))
        print(json.dumps({k: v for k, v in m.items() if k != "eval_at"}, indent=2))
        print(f"-> {p}", flush=True)
    return state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--through", type=int, default=1, help="run stages 1..N per arm")
    ap.add_argument("--arms", default="0,A,B")
    ap.add_argument("--steps", type=int, default=3000, help="Arm B ParticleGAN steps")
    ap.add_argument("--fit-steps", type=int, default=1000, help="Arm A regression steps")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()

    train, heldout, net = harvest()
    ref = {"guide_self_paired_mse": 0.0,
           "swap": swap_diagnostic(heldout),
           "note": "guide vs itself is 0 by construction; swap is the pooled-metric tripwire"}
    Path(args.outdir).mkdir(parents=True, exist_ok=True)
    (Path(args.outdir) / "references.json").write_text(json.dumps(ref, indent=2))
    print(json.dumps(ref, indent=2), flush=True)

    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        run_arm(arm, args.through, args.steps, args.fit_steps, args.device, args.outdir)


if __name__ == "__main__":
    main()
