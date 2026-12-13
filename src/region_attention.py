"""Train a single Transformer over explicit metre-region comparison features."""

import argparse
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from baseline import (
    CURVES, METER_FEATURE_COUNT, OPTIONAL_DROP_PROBABILITY, SLOPE_COUNT, SPLIT_SEED, add_meter_features,
    collate, configure_reproducibility, depth_neighbourhood_credit, only_common_curves,
    prepare, score_rows, select_device, soft_depth_loss,
)


REGION_M = 2
SHORTLIST_SIZE = 3
WIDTH = 40
CURVE_COUNT = len(CURVES)
SIGNALS = CURVE_COUNT + SLOPE_COUNT
DIAGONAL_OFFSETS = ((0, 0), (1, 1), (1, 2), (2, 1), (2, 2),
                    (-1, -1), (-1, -2), (-2, -1), (-2, -2))
PAIR_CONTEXT_ANCHORS = 7


def region_membership(depth, padding, metres=REGION_M):
    ticks = (depth * 10_000).round().long()
    region = ((ticks - ticks[:, :1]) // (metres * 10_000)).masked_fill(padding, 0)
    membership = F.one_hot(region).masked_fill(padding[..., None], 0).to(torch.float32)
    return region, membership, ~membership.bool().any(dim=1)


def describe_regions(tokens, membership):
    values = torch.cat((tokens[..., :CURVE_COUNT], tokens[..., 2 * CURVE_COUNT:2 * CURVE_COUNT + SLOPE_COUNT]), dim=-1)
    observed = torch.cat((tokens[..., CURVE_COUNT:2 * CURVE_COUNT], tokens[..., -1 - SLOPE_COUNT:-1]), dim=-1)
    total = membership.transpose(1, 2) @ observed
    mean = (membership.transpose(1, 2) @ (values * observed)) / total.clamp_min(1.)
    return mean, total / membership.sum(dim=1)[..., None].clamp_min(1.)


def axis_position(count, x):
    position = torch.arange(count, device=x.device, dtype=x.dtype)
    channels = torch.arange(0, WIDTH, 2, device=x.device, dtype=x.dtype)
    phase = position[:, None] * torch.exp(-math.log(10_000.) * channels / WIDTH)
    return torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(-2).unsqueeze(0)


class RegionAttentionBlock(nn.Module):
    def __init__(self, dropout=.1):
        super().__init__()
        self.along_a = nn.MultiheadAttention(WIDTH, 4, dropout=dropout, batch_first=True)
        self.along_b = nn.MultiheadAttention(WIDTH, 4, dropout=dropout, batch_first=True)
        self.a_norm = nn.LayerNorm(WIDTH)
        self.b_norm = nn.LayerNorm(WIDTH)
        self.output_norm = nn.LayerNorm(WIDTH)
        self.mlp = nn.Sequential(nn.Linear(WIDTH, 2 * WIDTH), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(2 * WIDTH, WIDTH))
        self.dropout = nn.Dropout(dropout)

    def attend(self, x, padding, attention, norm):
        pairs, outer, inner, _ = x.shape
        rows = x.reshape(pairs * outer, inner, WIDTH)
        mask = padding[:, None, :].expand(pairs, outer, inner).reshape(pairs * outer, inner)
        positioned = rows + axis_position(inner, rows)
        context, _ = attention(positioned, positioned, rows, key_padding_mask=mask, need_weights=False)
        return norm(rows + self.dropout(context)).reshape_as(x)

    def forward(self, x, a_pad, b_pad):
        x = self.attend(x, a_pad, self.along_a, self.a_norm)
        x = self.attend(x.transpose(1, 2), b_pad, self.along_b, self.b_norm).transpose(1, 2)
        x = self.output_norm(x + self.dropout(self.mlp(x)))
        return x.masked_fill((b_pad[:, :, None] | a_pad[:, None, :])[..., None], 0.)


class LocalDiagonalAttention(nn.Module):
    """Direct attention to nearby comparisons that advance along both wells."""

    def __init__(self, width=WIDTH, dropout=.1):
        super().__init__()
        self.heads = 4
        self.head_width = width // self.heads
        self.qkv = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width)
        self.bias = nn.Parameter(torch.zeros(len(DIAGONAL_OFFSETS), self.heads))
        self.register_buffer('offsets', torch.tensor(DIAGONAL_OFFSETS), persistent=False)
        self.norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, a_pad, b_pad):
        pairs, nb, na, _ = x.shape
        valid = ~(b_pad[:, :, None] | a_pad[:, None, :]).flatten(1)
        rows = torch.arange(nb, device=x.device)[:, None, None] + self.offsets[:, 0]
        cols = torch.arange(na, device=x.device)[None, :, None] + self.offsets[:, 1]
        inside = ((rows >= 0) & (rows < nb) & (cols >= 0) & (cols < na)).flatten(0, 1)
        neighbour = (rows.clamp(0, nb - 1) * na + cols.clamp(0, na - 1)).flatten(0, 1)
        can_attend = inside[None, :, :] & valid[:, neighbour]
        # Empty queries still get a finite softmax. Their resulting embeddings are masked out.
        can_attend[..., 0] = True

        flat = x.flatten(1, 2)
        q, k, v = self.qkv(flat).unflatten(-1, (3, self.heads, self.head_width)).unbind(-3)
        keys, values = k[:, neighbour], v[:, neighbour]
        scaled = (q.unsqueeze(2) * keys).sum(-1) * self.head_width ** -.5 + self.bias
        attention = scaled.masked_fill(~can_attend[..., None], -torch.inf).softmax(dim=2)
        context = (self.dropout(attention)[..., None] * values).sum(dim=2).flatten(-2)
        result = self.norm(flat + self.dropout(self.output(context)))
        return result.masked_fill(~valid[..., None], 0.).reshape_as(x)


class PairContextRanking(nn.Module):
    """Score a candidate against learned evidence spread across the well pair."""

    def __init__(self, dropout=.1):
        super().__init__()
        self.heads = 4
        self.head_width = WIDTH // self.heads
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.output = nn.Linear(WIDTH, WIDTH)
        self.norm = nn.LayerNorm(WIDTH)
        self.delta = nn.Linear(WIDTH, 1)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer('anchor_steps', torch.arange(PAIR_CONTEXT_ANCHORS), persistent=False)
        self.register_buffer('a_neighbours', torch.tensor([-2, 0, 2]), persistent=False)

    def evidence_locations(self, a_pad, b_pad):
        # Coordinates describe which cells the attention may inspect, in 2 m regions.
        pairs, na = a_pad.shape
        nb = b_pad.shape[1]
        b = torch.arange(nb, device=b_pad.device)
        a = torch.arange(na, device=a_pad.device)
        last_b = b.masked_fill(b_pad, 0).amax(dim=-1)
        span = PAIR_CONTEXT_ANCHORS - 1
        anchors = (last_b[:, None] * self.anchor_steps + span // 2) // span
        distinct = F.pad(anchors[:, 1:].ne(anchors[:, :-1]), (1, 0), value=True)
        other_section = anchors[:, None, :].ne(b[None, :, None]) & distinct[:, None, :]
        displacement = anchors[:, None, :] - b[None, :, None]
        columns = a[None, None, :, None, None] + displacement[:, :, None, :, None] + self.a_neighbours
        inside_a = (columns >= 0) & (columns < na)
        locations = (anchors[:, None, None, :, None] * na + columns.clamp(0, na - 1)).reshape(pairs, na * nb, -1)
        in_window = (inside_a & other_section[:, :, None, :, None]).reshape_as(locations)
        return locations, in_window

    def forward(self, volume, a_pad, b_pad):
        pairs, nb, na, _ = volume.shape
        flat = volume.flatten(1, 2)
        valid = ~(b_pad[:, :, None] | a_pad[:, None, :]).flatten(1)
        locations, in_window = self.evidence_locations(a_pad, b_pad)
        pair = torch.arange(pairs, device=volume.device)[:, None, None]
        allowed = in_window & valid[pair, locations]
        q, k, v = self.qkv(flat).unflatten(-1, (3, self.heads, self.head_width)).unbind(-3)
        keys = torch.cat((k.unsqueeze(2), k[pair, locations]), dim=2)
        values = torch.cat((v.unsqueeze(2), v[pair, locations]), dim=2)
        # The centre is always available, so softmax stays finite for padded queries.
        allowed = F.pad(allowed, (1, 0), value=True)
        logits = (q.unsqueeze(2) * keys).sum(-1) * self.head_width ** -.5
        weights = logits.masked_fill(~allowed[..., None], -torch.inf).softmax(dim=2)
        evidence = (self.dropout(weights)[..., None] * values).sum(dim=2).flatten(-2)
        updated = self.norm(flat + self.dropout(self.output(evidence)))
        return self.delta(updated).squeeze(-1).masked_fill(~valid, 0.).reshape(pairs, nb, na)


class RegionAttention(nn.Module):
    def __init__(self, diagonal=False, pair_context=False):
        super().__init__()
        self.comparison = nn.Linear(3 * SIGNALS, WIDTH)
        self.blocks = nn.ModuleList([RegionAttentionBlock() for _ in range(2)])
        self.region_score = nn.Linear(WIDTH, 1)
        self.fine_input = nn.Linear(METER_FEATURE_COUNT - 1, 32)
        self.fine_conv = nn.Conv1d(32, 32, kernel_size=5, padding=2)
        self.fine_norm = nn.LayerNorm(32)
        self.query = nn.Linear(32, 32)
        self.key = nn.Linear(32, 32)
        self.no_match = nn.Sequential(nn.Linear(WIDTH + 32, 24), nn.GELU(), nn.Linear(24, 1))
        self.diagonal = LocalDiagonalAttention() if diagonal else None
        self.pair_context = PairContextRanking() if pair_context else None

    def fine_tokens(self, x, padding):
        tokens = self.fine_input(x[..., :-1]).masked_fill(padding[..., None], 0.)
        local = self.fine_conv(tokens.transpose(1, 2)).transpose(1, 2)
        return self.fine_norm(tokens + F.gelu(local))

    def forward(self, batch, stress=False):
        a, b = batch['a'], batch['b']
        if stress:
            a, b = only_common_curves(a), only_common_curves(b)
        ai, a_member, a_pad = region_membership(batch['a_depth'], batch['a_pad'])
        bi, b_member, b_pad = region_membership(batch['b_depth'], batch['b_pad'])
        av, af = describe_regions(a, a_member)
        bv, bf = describe_regions(b, b_member)
        jointly_observed = (bf[:, :, None, :] * af[:, None, :, :]).sqrt()
        difference = (bv[:, :, None, :] - av[:, None, :, :]).abs().log1p() * jointly_observed
        agreement = bv.tanh()[:, :, None, :] * av.tanh()[:, None, :, :] * jointly_observed
        volume = self.comparison(torch.cat((difference, agreement, jointly_observed), dim=-1))
        volume = self.blocks[0](volume, a_pad, b_pad)
        if self.diagonal is not None:
            volume = self.diagonal(volume, a_pad, b_pad)
        volume = self.blocks[1](volume, a_pad, b_pad)
        region = self.region_score(volume).squeeze(-1)
        if self.pair_context is not None:
            region = region + self.pair_context(volume, a_pad, b_pad)
        region = region.masked_fill(a_pad[:, None, :], -torch.inf)
        region_context = (region.softmax(dim=-1)[..., None] * volume).sum(dim=2)
        b_tokens = self.fine_tokens(b, batch['b_pad'])
        a_tokens = self.fine_tokens(a, batch['a_pad'])
        context = region_context.gather(1, bi[..., None].expand(-1, -1, WIDTH))
        no_match = self.no_match(torch.cat((context, b_tokens), dim=-1))
        region_at_b = region.gather(1, bi[..., None].expand(-1, -1, region.shape[-1]))

        # The fine scores form a conditional distribution inside each A region.
        fine = 8. * (F.normalize(self.query(b_tokens), dim=-1) @ F.normalize(self.key(a_tokens), dim=-1).transpose(1, 2))
        region_mass = fine.exp().masked_fill(batch['a_pad'][:, None, :], 0.) @ a_member
        a_index = ai[:, None, :].expand(-1, fine.shape[1], -1)
        normalization = region_mass.clamp_min(1e-12).log().gather(2, a_index)
        logits = region_at_b.gather(2, a_index) + fine - normalization
        logits = logits.masked_fill(batch['a_pad'][:, None, :], -torch.inf)

        # Only the three highest-scoring A regions can supply a submitted depth.
        k = min(SHORTLIST_SIZE, region.shape[-1])
        shortlist = region_at_b.topk(k=k, dim=-1).indices
        eligible = ai[:, None, :, None].eq(shortlist[:, :, None, :]).any(dim=-1) & ~batch['a_pad'][:, None, :]
        return torch.cat((logits, no_match), dim=-1), eligible


def depth_and_advantage(logits, eligible, depth):
    candidate_logits = logits[..., :-1].masked_fill(~eligible, -torch.inf)
    probability = torch.cat((candidate_logits, logits[..., -1:]), dim=-1).softmax(dim=-1)
    credit = depth_neighbourhood_credit(depth, probability.dtype)
    support = (probability[..., :-1] @ credit).masked_fill(~eligible, -torch.inf)
    best, index = support.max(dim=-1)
    return depth.gather(1, index), best - probability[..., -1]


def predict(logits, eligible, depth):
    forced, advantage = depth_and_advantage(logits, eligible, depth)
    return forced.masked_fill(advantage <= 0, -1.), forced


def make_optimizer(model):
    return torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.01)


def to_device(batch, device):
    return {key: value.to(device) for key, value in batch.items()}


def drop_training_curves(batch, rng):
    masked = torch.from_numpy(rng.random(len(batch['a'])) < OPTIONAL_DROP_PROBABILITY)
    for side in ('a', 'b'):
        batch[side][masked] = only_common_curves(batch[side][masked])
    return int(masked.sum())


def train_step(model, optimizer, batch):
    optimizer.zero_grad(set_to_none=True)
    logits, _ = model(batch)
    loss = soft_depth_loss(logits, batch)
    loss.backward()
    optimizer.step()
    return loss.detach()


def check_memory(pairs, device, diagonal=False, pair_context=False):
    model = RegionAttention(diagonal=diagonal, pair_context=pair_context).to(device)
    batch = to_device(collate(pairs), device)
    optimizer = make_optimizer(model)
    torch.cuda.reset_peak_memory_stats(device)
    loss = train_step(model, optimizer, batch)
    torch.cuda.synchronize(device)
    allocated = torch.cuda.max_memory_allocated(device) / 1024**2
    reserved = torch.cuda.max_memory_reserved(device) / 1024**2
    for parameter in model.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
    assert torch.isfinite(loss)
    print(f"Memory check padded A/B {batch['a'].shape[1]}/{batch['b'].shape[1]} rows, "
          f"forward/backward/AdamW peak {allocated:.1f} MiB allocated, {reserved:.1f} MiB reserved", flush=True)

    model.eval()
    with torch.no_grad():
        one = to_device(collate([pairs[-1]]), device)
        alone, _ = model(one)
        padded, eligible = model(batch)
        a_len, b_len = one['a'].size(1), one['b'].size(1)
        torch.testing.assert_close(padded[-1, :b_len, :a_len], alone[0, :, :-1], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(padded[-1, :b_len, -1], alone[0, :, -1], atol=1e-4, rtol=1e-4)
        assert not (eligible & batch['a_pad'][:, None, :]).any()
    return allocated, reserved


@torch.no_grad()
def evaluate(model, loader, device, stress=False):
    model.eval()
    totals = torch.zeros((2, 8), dtype=torch.float64, device=device)
    loss_sum = 0.
    for raw in loader:
        batch = to_device(raw, device)
        logits, eligible = model(batch, stress=stress)
        prediction, forced = predict(logits, eligible, batch['a_depth'])
        depth = batch['depth']
        valid = ~batch['b_pad']
        loss_sum += float(soft_depth_loss(logits, batch)) * int(valid.sum())
        matched = valid & depth.ne(-1.)
        cost, missed, false = score_rows(prediction, depth)
        direction = depth - batch['a_depth'][:, :1] - (batch['b_depth'] - batch['b_depth'][:, :1])
        shifted = torch.stack([torch.quantile(d[t], .5) > 5. if t.any() else t.new_tensor(False)
                               for d, t in zip(direction, matched)])
        distance = (batch['a_depth'][:, None, :] - depth[..., None]).abs()
        covered = ((distance < 5.) & eligible).any(dim=-1)
        closest = (forced - depth).abs() < 5.
        for i, take in enumerate((valid, valid & shifted[:, None])):
            true = matched & take
            totals[i] += torch.stack((take.any(dim=1).sum(), take.sum(), true.sum(), cost[take].sum(),
                                      (missed & take).sum(), (false & take).sum(),
                                      (closest & true).sum(), (covered & true).sum()))
    results = []
    for subset, values in zip(('all', 'positive_offset_over_5m'), totals.cpu().tolist()):
        pairs, rows, matched, error, missed, false, near, covered = values
        results.append(dict(curves='GR/RES/RESS' if stress else 'original', subset=subset,
                            score_m=(error + 5. * (missed + false)) / rows, rows=int(rows), pairs=int(pairs),
                            missed_matches=int(missed), false_matches=int(false), depth_component_m=error / rows,
                            val_ce=loss_sum / rows if subset == 'all' else None, within_5m=near / matched,
                            shortlist_coverage_5m=covered / matched))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--zip', type=Path, default=Path.home() / 'Downloads' / 'math482-well-correlation-2026.zip')
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--diagonal', action='store_true', help='Compare axial attention with an added local diagonal layer.')
    parser.add_argument('--drop-optional', action='store_true', help='Train with only the three core curves on half the pairs.')
    parser.add_argument('--pair-context', action='store_true', help='Rerank regions using learned attention to distant well sections.')
    args = parser.parse_args()
    if args.weights is None:
        variant = '_diagonal' if args.diagonal else ''
        if args.pair_context:
            variant += '_pair_context'
        if args.drop_optional:
            variant += '_drop_optional'
        args.weights = Path(__file__).with_name(f'region_attention{variant}_fixed40_weights.pt')
    history_path = args.weights.with_suffix('.csv')
    comparison_path = args.weights.with_name(args.weights.stem.removesuffix('_weights') + '_comparison.csv')
    for path in (args.weights, history_path, comparison_path):
        if path.exists():
            raise FileExistsError(path)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    configure_reproducibility(SPLIT_SEED)
    device = select_device('cuda')
    prepared = prepare(args.zip)
    add_meter_features(prepared)
    a_max = max(prepared.train, key=lambda pair: len(pair.a.depth))
    b_max = max(prepared.train, key=lambda pair: len(pair.b.depth))
    if args.pair_context:
        print('Hypothesis: learned evidence from sections spread across the pair improves the first A proposal '
              'within 5 m and the validation score at the same false-match count. Compare original, '
              'GR/RES/RESS, large shifts and internal no-match gaps.', flush=True)
    elif args.drop_optional:
        print('Hypothesis: masking optional curves during training improves the GR/RES/RESS-only '
              'validation score relative to the same architecture. Check the original validation score and false matches. '
              f'Masking probability per training pair: {OPTIONAL_DROP_PROBABILITY:.0%}.', flush=True)
    elif args.diagonal:
        print('Hypothesis: direct diagonal attention improves accepted predictions within 5 m '
              'at the same false-match count on validation pairs with large positive offsets. '
              'Compare official scores in original and GR/RES/RESS conditions.', flush=True)
    memory_pairs = [a_max, b_max, a_max, min(prepared.train, key=lambda pair: len(pair.a.depth))]
    memory = check_memory(memory_pairs, device, diagonal=args.diagonal, pair_context=args.pair_context)
    torch.cuda.empty_cache()

    configure_reproducibility(SPLIT_SEED)
    model = RegionAttention(diagonal=args.diagonal, pair_context=args.pair_context).to(device)
    optimizer = make_optimizer(model)
    total = sum(p.numel() for p in model.parameters())
    attention = sum(p.numel() for p in model.blocks.parameters())
    if model.diagonal is not None:
        attention += sum(p.numel() for p in model.diagonal.parameters())
    if model.pair_context is not None:
        attention += sum(p.numel() for p in model.pair_context.parameters())
    assert total <= 100_000 and attention > total / 2
    hardware = torch.cuda.get_device_name(device)
    print(f'{hardware}; {total:,} parameters, of which {attention:,} in the Transformer blocks; '
          f'cuDNN deterministic={torch.backends.cudnn.deterministic}, benchmark={torch.backends.cudnn.benchmark}')
    train = DataLoader(prepared.train, batch_size=4, collate_fn=collate, shuffle=True,
                       generator=torch.Generator().manual_seed(SPLIT_SEED))
    validation = DataLoader(prepared.validation, batch_size=4, collate_fn=collate)
    mask_rng = np.random.default_rng(np.random.SeedSequence([SPLIT_SEED, 1]))
    started = time.perf_counter()
    best_score, history = float('inf'), []
    for epoch in range(1, 41):
        model.train()
        loss_sum, count, masked_pairs = 0., 0, 0
        for raw in train:
            if args.drop_optional:
                masked_pairs += drop_training_curves(raw, mask_rng)
            rows = int((~raw['b_pad']).sum())
            loss_sum += float(train_step(model, optimizer, to_device(raw, device))) * rows
            count += rows
        primary = evaluate(model, validation, device)[0]
        history.append(dict(epoch=epoch, updates=epoch * len(train), train_ce=loss_sum / count,
                            optional_masked_pairs=masked_pairs, elapsed_s=time.perf_counter() - started, **primary))
        print(f"Epoch {epoch:02d} | train CE {loss_sum / count:.4f} | val {primary['score_m']:.4f} m | "
              f"top 1 within 5 m {primary['within_5m']:.2%} | false {primary['false_matches']}", flush=True)
        if primary['score_m'] < best_score:
            best_score, best_epoch = primary['score_m'], epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    model.load_state_dict(best_state)
    comparison = pd.DataFrame(evaluate(model, validation, device) + evaluate(model, validation, device, stress=True))
    comparison.insert(0, 'selected_epoch', best_epoch)
    comparison['parameters'] = total
    comparison['updates'] = history[-1]['updates']
    comparison['training_s'] = history[-1]['elapsed_s']
    comparison['hardware'] = hardware
    comparison['seed'] = SPLIT_SEED
    comparison['split_seed'] = SPLIT_SEED
    comparison['optional_mask_probability'] = OPTIONAL_DROP_PROBABILITY if args.drop_optional else 0.
    comparison['optional_masked_pairs'] = sum(row['optional_masked_pairs'] for row in history)
    comparison['smoke_peak_allocated_mib'], comparison['smoke_peak_reserved_mib'] = memory
    with args.weights.open('xb') as file:
        torch.save(best_state, file)
    pd.DataFrame(history).to_csv(history_path, mode='x', index=False)
    comparison.to_csv(comparison_path, mode='x', index=False)
    print(comparison.round(6).to_string(index=False))


if __name__ == '__main__':
    main()
