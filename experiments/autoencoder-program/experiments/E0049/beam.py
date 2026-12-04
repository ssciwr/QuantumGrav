"""E0049 beam decoding over parent-set decisions inside the free rollout (see plan.md, Decoding rule).

The beam uses only the model's own predictions: encoder residual, decoder parent logits, the cutoff and the generated prefix. No target enters.
Greedy proposal: the existing comparison (logits + residual).sigmoid() > cutoff, exactly as in analysis/atom_tables/autoencoder/evaluate_decoding.rollout.
"""
import math
import torch
import torch.nn.functional as F

ATOMS = 64


def accept_and_block(proposals, ancestors, t):
    """Greedy accept-and-block (evaluate_decoding.rollout) for proposals [n,E,t] against ancestors [n,64,64]; returns accepted [n,E,t] and the child's ancestor row [n,E,t]."""
    blocked = torch.zeros_like(proposals)
    accepted = torch.zeros_like(proposals)
    for i in range(t - 1, -1, -1):
        accept = proposals[:, :, i] & ~blocked[:, :, i]
        accepted[:, :, i] = accept
        blocked |= accept.unsqueeze(-1) & ancestors[:, i, :t].unsqueeze(1)
    return accepted, blocked | accepted


@torch.no_grad()
def beam_rollout(model, residual, cutoff, width, flips=4):
    """Beam search of `width` hypotheses per graph. residual [B,64,64]; cutoff is a python float in (0,1).
    Returns dict: generated [B,64,64] (best hypothesis), proposed [B,64,64] (proposal vectors along the returned path), score [B] (float64 cumulative),
    departures [B] (child steps whose chosen accepted set differs from the greedy expansion of the same hypothesis), survivors [B,63] (valid hypotheses kept after each step)."""
    B = len(residual)
    W = width
    n = B * W
    logit_q = math.log(cutoff / (1.0 - cutoff))
    res_rows = residual.repeat_interleave(W, dim=0)
    states = model.latent.expand(n, -1).unsqueeze(1)
    generated = torch.zeros((n, ATOMS, ATOMS), dtype=torch.bool)
    ancestors = torch.zeros_like(generated)
    proposed = torch.zeros_like(generated)
    score = torch.full((n,), -math.inf, dtype=torch.float64)
    score.view(B, W)[:, 0] = 0.0
    departures = torch.zeros(n, dtype=torch.int64)
    survivors = torch.zeros((B, ATOMS - 1), dtype=torch.int64)
    for t in range(1, ATOMS):
        logits = model.base.parent_logit_mlp(model.parent_inputs(states, t)).squeeze(-1)
        total = logits + res_rows[:, :t, t]
        greedy = total.sigmoid() > cutoff            # the greedy proposal comparison, unchanged
        s = total.double() - logit_q                  # shifted logit
        m = min(flips, t)
        order = torch.sort(s.abs(), dim=1, stable=True).indices[:, :m]   # smallest |s|, ties by index i
        flip = torch.zeros((n, m, t), dtype=torch.bool).scatter_(2, order.unsqueeze(-1), True)
        proposals = torch.cat((greedy.unsqueeze(1), greedy.unsqueeze(1) ^ flip), dim=1)   # [n,1+m,t]
        E = 1 + m
        step = torch.where(proposals, F.logsigmoid(s).unsqueeze(1), F.logsigmoid(-s).unsqueeze(1)).sum(-1)   # [n,E] float64
        accepted, child_ancestors = accept_and_block(proposals, ancestors, t)
        cand = score.unsqueeze(1) + step
        # merge identical generated matrices (only possible inside one hypothesis): keep the higher score, ties to the earlier expansion
        same = (accepted.unsqueeze(2) == accepted.unsqueeze(1)).all(-1)   # [n,E,E]
        better = cand.unsqueeze(1) > cand.unsqueeze(2)                    # [n,j,j'] : candidate j' beats j on score
        tie_earlier = (cand.unsqueeze(1) == cand.unsqueeze(2)) & torch.tril(torch.ones(E, E, dtype=torch.bool), diagonal=-1).unsqueeze(0)   # j' < j
        eye = torch.eye(E, dtype=torch.bool).unsqueeze(0)
        dominated = (same & ~eye & (better | tie_earlier)).any(-1)
        cand = cand.masked_fill(dominated, -math.inf)
        # keep the top W by cumulative score; flat order = hypothesis rank then expansion order, stable sort breaks ties by it
        flat = cand.view(B, W * E)
        top = torch.sort(flat, dim=1, descending=True, stable=True).indices[:, :W]   # [B,W]
        source = (torch.arange(B).unsqueeze(1) * W + top // E).reshape(-1)           # global hypothesis row
        expansion = (top % E).reshape(-1)
        new_score = flat.gather(1, top).reshape(-1)
        acc = accepted[source, expansion]                                           # [n,t]
        generated = generated[source].clone(); generated[:, :t, t] = acc
        ancestors = ancestors[source].clone(); ancestors[:, t, :t] = child_ancestors[source, expansion]
        proposed = proposed[source].clone(); proposed[:, :t, t] = proposals[source, expansion]
        departures = departures[source] + (acc != accepted[source, 0]).any(-1).long()
        if t < ATOMS - 1:
            nxt = model.next_state(acc, states[source])
            states = torch.cat((states[source], nxt.unsqueeze(1)), dim=1)
        else:
            states = states[source]
        score = new_score
        survivors[:, t - 1] = torch.isfinite(score).view(B, W).sum(1)
    best = torch.arange(B) * W
    return {'generated': generated[best], 'proposed': proposed[best], 'score': score[best], 'departures': departures[best], 'survivors': survivors}


@torch.no_grad()
def replay_path_score(model, residual, generated, proposed, cutoff):
    """Independent recomputation: teacher-force the returned generated matrix through the decoder, rebuild shifted logits, sum the step scores of the stored proposal vectors in step order,
    and check that accept-and-block of each stored proposal reproduces the generated column. Returns (score [B] float64, columns_reproduced [B] bool)."""
    B = len(residual)
    logit_q = math.log(cutoff / (1.0 - cutoff))
    states = [model.latent.expand(B, -1)]
    ancestors = torch.zeros_like(generated)
    total_score = torch.zeros(B, dtype=torch.float64)
    ok = torch.ones(B, dtype=torch.bool)
    for t in range(1, ATOMS):
        previous = torch.stack(states, dim=1)
        logits = model.base.parent_logit_mlp(model.parent_inputs(previous, t)).squeeze(-1)
        s = (logits + residual[:, :t, t]).double() - logit_q
        prop = proposed[:, :t, t]
        total_score = total_score + torch.where(prop, F.logsigmoid(s), F.logsigmoid(-s)).sum(-1)
        accepted, child_ancestors = accept_and_block(prop.unsqueeze(1), ancestors, t)
        column = generated[:, :t, t]
        ok &= (accepted[:, 0] == column).all(-1)
        ancestors[:, t, :t] = child_ancestors[:, 0]
        if t < ATOMS - 1:
            states.append(model.next_state(column, previous))
    return total_score, ok
