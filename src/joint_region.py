"""Train one well-pair Transformer for depth selection and overlap decisions."""

import argparse
from pathlib import Path
import time
from typing import NamedTuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from baseline import (
    CURVES, METER_CURVES, OPTIONAL, SLOPE_COUNT, SPLIT_SEED, WELL_VIEW_MIN_IQR, WELL_VIEW_MIN_READINGS, add_meter_features,
    collate, configure_reproducibility, depth_neighbourhood_credit, only_common_curves,
    prepare, score_rows, select_device,
)
from region_attention import (
    CURVE_COUNT, WIDTH, LocalDiagonalAttention, PairContextRanking, RegionAttentionBlock,
    describe_regions, make_optimizer, region_membership, to_device,
)
from mud_resistivity import MudResistivityView, collate_mud, fit_interaction_scale
from well_augmentation import (
    AUGMENT_PROBABILITY, LEVEL_SHIFT_PROBABILITY, LOCAL_WARP_PROBABILITY, fit_local_depth_warp,
    fit_measurement_shift, fit_perturbations, perturb_pair, shift_measurement_levels, warp_reference_depth,
)


FINE_WIDTH = 32
METER_OFFSETS_TICKS = (-10_000, -5_000, 0, 5_000, 10_000)
SHAPE_WINDOW_TICKS = 60_000  # Six metres on either side of each measured depth.
CORE_REGION_SIGNALS = [*METER_CURVES, *range(CURVE_COUNT, CURVE_COUNT + SLOPE_COUNT)]
SHORTLIST = 3
SHORTLIST_RANK_MARGIN = .05


def measured_window(tokens, depth, padding, offsets):
    """Interpolate a physical-depth stencil, masking endpoints across missing readings."""
    ticks = (depth * 10_000).round().long()
    queries = ticks[..., None] + offsets
    grid = ticks.masked_fill(padding, torch.iinfo(ticks.dtype).max)
    right_index = torch.searchsorted(grid, queries.flatten(1), right=False)
    right_index = right_index.clamp_max(grid.shape[1] - 1)
    right_ticks = ticks.gather(1, right_index)
    exact = right_ticks.eq(queries.flatten(1))
    left_index = torch.where(exact, right_index, (right_index - 1).clamp_min(0))
    left_ticks = ticks.gather(1, left_index)
    in_range = (~padding.gather(1, right_index) & (queries.flatten(1) >= left_ticks)
                & (queries.flatten(1) <= right_ticks))
    fraction = ((queries.flatten(1) - left_ticks) / (right_ticks - left_ticks).clamp_min(1)).to(tokens.dtype)
    idx = torch.arange(len(tokens), device=tokens.device)[:, None]
    left = tokens[idx, left_index, :2 * CURVE_COUNT]
    right = tokens[idx, right_index, :2 * CURVE_COUNT]
    left_values, left_present = left.chunk(2, dim=-1)
    right_values, right_present = right.chunk(2, dim=-1)
    available = in_range[..., None] & left_present.bool() & right_present.bool()
    values = torch.lerp(left_values, right_values, fraction[..., None]).masked_fill(~available, 0.)
    shape = (*depth.shape, offsets.numel(), CURVE_COUNT)
    return values.reshape(shape), available.reshape(shape)


class WellPrediction(NamedTuple):
    depth_logits: torch.Tensor
    gain_given_match: torch.Tensor
    state_logits: torch.Tensor
    eligible: torch.Tensor
    offset_prior: torch.Tensor | None = None
    offset_depths: torch.Tensor | None = None


def well_scale(tokens, padding):
    """Compute a deterministic median/IQR feature for each input well independently."""
    values = tokens[..., METER_CURVES]
    observed = tokens[..., [i + CURVE_COUNT for i in METER_CURVES]].bool() & ~padding[..., None]
    ordered = values.masked_fill(~observed, torch.inf).sort(dim=1).values
    ordered = ordered.masked_fill(~ordered.isfinite(), 0.)
    length = (observed.sum(dim=1) - 1).clamp_min(0)
    quantile = torch.tensor([.25, .5, .75], device=tokens.device, dtype=tokens.dtype)[None, :, None]
    rank = length[:, None, :] * quantile
    low = rank.floor().long()
    high = rank.ceil().long()
    quartiles = torch.lerp(ordered.gather(1, low), ordered.gather(1, high), rank - low)
    q1, center, q3 = quartiles.unbind(1)
    iqr = q3 - q1
    safe = (length + 1 >= WELL_VIEW_MIN_READINGS) & (iqr >= WELL_VIEW_MIN_IQR)
    return center.masked_fill(~safe, 0.), iqr.masked_fill(~safe, 1.), safe


class JointRegionTransformer(nn.Module):
    def __init__(self, well_view=False, *, offset_blocks=None, local_shape_view=False, mud_resistivity_view=False,
                 dropout=.1):
        super().__init__()
        self.core_comparison = nn.Linear(3 * len(CORE_REGION_SIGNALS), WIDTH)
        self.optional_comparison = nn.Linear(3 * len(OPTIONAL), WIDTH, bias=False)
        self.blocks = nn.ModuleList([RegionAttentionBlock(dropout), RegionAttentionBlock(dropout)]) if offset_blocks is None else offset_blocks
        self.diagonal = LocalDiagonalAttention(dropout=dropout) if offset_blocks is None else None
        self.pair_context = PairContextRanking(dropout) if offset_blocks is None else None
        self.region_score = nn.Linear(WIDTH, 1)
        self.core_fine = nn.Linear(2 * len(METER_OFFSETS_TICKS) * len(METER_CURVES) + 2 * SLOPE_COUNT, FINE_WIDTH)
        self.optional_fine = nn.Linear(2 * len(METER_OFFSETS_TICKS) * len(OPTIONAL), FINE_WIDTH, bias=False)
        self.fine_norm = nn.LayerNorm(FINE_WIDTH)
        self.query = nn.Linear(FINE_WIDTH, FINE_WIDTH)
        self.key = nn.Linear(FINE_WIDTH, FINE_WIDTH)
        self.overlap_input = nn.Linear(WIDTH + FINE_WIDTH + 2, FINE_WIDTH)
        self.overlap_encoder = nn.TransformerEncoderLayer(FINE_WIDTH, 4, dim_feedforward=64, dropout=dropout,
                                                          batch_first=True)
        self.overlap_score = nn.Sequential(nn.Linear(2 * FINE_WIDTH, FINE_WIDTH), nn.GELU(), nn.Linear(FINE_WIDTH, 3))
        self.register_buffer('meter_offsets', torch.tensor(METER_OFFSETS_TICKS), persistent=False)
        self.shape_comparison = nn.Linear(3 * len(METER_CURVES), WIDTH, bias=False) if well_view else None
        self.shape_fine = nn.Linear(len(METER_OFFSETS_TICKS) * len(METER_CURVES), FINE_WIDTH, bias=False) if well_view else None
        self.local_comparison = nn.Linear(3 * len(METER_CURVES), WIDTH, bias=False) if local_shape_view else None
        self.local_fine = nn.Linear(2 * len(METER_CURVES), FINE_WIDTH, bias=False) if local_shape_view else None
        self.mud_resistivity = MudResistivityView(WIDTH, FINE_WIDTH) if mud_resistivity_view else None
        self.depth_transition = None
        self.paired_window = None
        self.multiscale_region = None

    def fine_encode(self, tokens, depth, padding, common_optional, well_view=None):
        values, available = measured_window(tokens, depth, padding, self.meter_offsets)
        core = torch.cat((values[..., METER_CURVES], available[..., METER_CURVES]), dim=-1).flatten(-2)
        core = torch.cat((core, tokens[..., 2 * CURVE_COUNT:-1]), dim=-1)
        optional = torch.cat((values[..., OPTIONAL], available[..., OPTIONAL]), dim=-1)
        both_measured = torch.cat((common_optional, common_optional), dim=-1)
        optional = optional * both_measured[:, None, None, :]
        features = self.core_fine(core) + self.optional_fine(optional.flatten(-2))
        if well_view is not None:
            center, iqr, usable = well_view
            normalized = (values[..., METER_CURVES] - center[:, None, None, :]) / iqr[:, None, None, :]
            normalized = normalized.masked_fill(~(available[..., METER_CURVES] & usable[:, None, None, :]), 0.)
            features = features + self.shape_fine(normalized.flatten(-2))
        return self.fine_norm(features).masked_fill(padding[..., None], 0.)

    def comparison_embedding(self, a, b, a_membership, b_membership, a_view=None, b_view=None):
        av, af = describe_regions(a, a_membership)
        bv, bf = describe_regions(b, b_membership)
        shared = (bf[:, :, None, :] * af[:, None, :, :]).sqrt()
        difference = (bv[:, :, None, :] - av[:, None, :, :]).abs().log1p() * shared
        agreement = bv.tanh()[:, :, None, :] * av.tanh()[:, None, :, :] * shared
        fields = (difference, agreement, shared)
        core = torch.cat([x[..., CORE_REGION_SIGNALS] for x in fields], dim=-1)
        optional = torch.cat([x[..., OPTIONAL] for x in fields], dim=-1)
        volume = self.core_comparison(core) + self.optional_comparison(optional)
        if a_view is not None:
            a_center, a_iqr, a_safe = a_view
            b_center, b_iqr, b_safe = b_view
            a_shape = (av[..., METER_CURVES] - a_center[:, None, :]) / a_iqr[:, None, :]
            b_shape = (bv[..., METER_CURVES] - b_center[:, None, :]) / b_iqr[:, None, :]
            shape_shared = shared[..., METER_CURVES] * (a_safe & b_safe)[:, None, None, :]
            shape_difference = (b_shape[:, :, None, :] - a_shape[:, None, :, :]).abs().log1p() * shape_shared
            shape_agreement = b_shape.tanh()[:, :, None, :] * a_shape.tanh()[:, None, :, :] * shape_shared
            volume = volume + self.shape_comparison(torch.cat((shape_difference, shape_agreement, shape_shared), dim=-1))
        return volume

    def region_evidence(self, volume, a_pad, b_pad):
        volume = self.blocks[0](volume, a_pad, b_pad)
        volume = self.diagonal(volume, a_pad, b_pad)
        volume = self.blocks[1](volume, a_pad, b_pad)
        region = self.region_score(volume).squeeze(-1) + self.pair_context(volume, a_pad, b_pad)
        return volume, region, None, None

    def local_shape(self, tokens, depth, padding):
        if self.local_comparison is None:
            return None
        ticks = (depth * 10_000).round().long()
        grid = ticks.masked_fill(padding, torch.iinfo(ticks.dtype).max)
        first = torch.searchsorted(grid, ticks - SHAPE_WINDOW_TICKS)
        stop = torch.searchsorted(grid, ticks + SHAPE_WINDOW_TICKS, right=True)
        width = int((stop - first).amax().clamp_min(1))
        index = first[..., None] + torch.arange(width, device=ticks.device)
        in_window = index < stop[..., None]
        safe_index = index.clamp_max(grid.shape[-1] - 1)
        pair = torch.arange(len(tokens), device=tokens.device)[:, None, None]
        values = tokens[..., METER_CURVES]
        observed = tokens[..., [i + CURVE_COUNT for i in METER_CURVES]].bool() & ~padding[..., None]
        usable = observed[pair, safe_index] & in_window[..., None]
        ordered = values[pair, safe_index].masked_fill(~usable, torch.inf).sort(dim=2).values
        ordered = ordered.masked_fill(~ordered.isfinite(), 0.)
        counts = usable.sum(dim=2)
        quantiles = torch.tensor([.25, .5, .75], dtype=values.dtype, device=values.device)[None, None, :, None]
        rank = (counts - 1).clamp_min(0).unsqueeze(2) * quantiles
        lo, hi = rank.floor().long(), rank.ceil().long()
        q1, center, q3 = torch.lerp(ordered.gather(2, lo), ordered.gather(2, hi), rank - lo).unbind(2)
        iqr = q3 - q1
        valid = observed & (counts >= WELL_VIEW_MIN_READINGS) & (iqr >= WELL_VIEW_MIN_IQR)
        shape = ((values - center) / iqr.clamp_min(WELL_VIEW_MIN_IQR)).masked_fill(~valid, 0.)
        return shape, valid.to(shape.dtype)

    def enrich_embedding(self, volume, a_shape, b_shape, a_membership, b_membership):
        if a_shape is None:
            return volume

        def by_region(shape, membership):
            values, observed = shape
            transposed = membership.transpose(1, 2)
            count = transposed @ observed
            mean = (transposed @ values) / count.clamp_min(1.)
            return mean, count / membership.sum(1)[..., None].clamp_min(1.)

        av, am = by_region(a_shape, a_membership)
        bv, bm = by_region(b_shape, b_membership)
        shared = (bm[:, :, None, :] * am[:, None, :, :]).sqrt()
        distance = (bv[:, :, None, :] - av[:, None, :, :]).abs().log1p() * shared
        agreement = bv.tanh()[:, :, None, :] * av.tanh()[:, None, :, :] * shared
        return volume + self.local_comparison(torch.cat((distance, agreement, shared), dim=-1))

    def enrich_fine(self, fine, shape, padding):
        if shape is None:
            return fine
        return (fine + self.local_fine(torch.cat(shape, dim=-1))).masked_fill(padding[..., None], 0.)

    def overlap_logits(self, volume, region, b_fine, b_membership, b_pad, bi):
        region_prob = region.softmax(dim=-1)
        pair_context = (region_prob[..., None] * volume).sum(dim=2)
        b_context = (b_membership.transpose(1, 2) @ b_fine) / b_membership.sum(1).clamp_min(1.)[..., None]
        peak = region_prob.amax(dim=-1, keepdim=True)
        position = (torch.arange(region.shape[1], device=region.device, dtype=region.dtype) / 50.)[None, :, None]
        position = position.expand(len(region), -1, -1)
        context = self.overlap_input(torch.cat((pair_context, b_context, peak, position), dim=-1))
        context = self.overlap_encoder(context, src_key_padding_mask=b_pad)
        at_b = context.gather(1, bi[..., None].expand(-1, -1, FINE_WIDTH))
        return self.overlap_score(torch.cat((at_b, b_fine), dim=-1))

    def forward(self, batch, stress=False):
        a, b = batch['a'], batch['b']
        if stress:
            a, b = only_common_curves(a), only_common_curves(b)
        a_depth, b_depth = batch['a_depth'], batch['b_depth']
        a_pad, b_pad = batch['a_pad'], batch['b_pad']
        ai, a_membership, a_region_pad = region_membership(a_depth, a_pad)
        bi, b_membership, b_region_pad = region_membership(b_depth, b_pad)
        a_view = well_scale(a, a_pad) if self.shape_comparison is not None else None
        b_view = well_scale(b, b_pad) if self.shape_comparison is not None else None
        a_shape, b_shape = self.local_shape(a, a_depth, a_pad), self.local_shape(b, b_depth, b_pad)
        volume = self.comparison_embedding(a, b, a_membership, b_membership, a_view, b_view)
        volume = self.enrich_embedding(volume, a_shape, b_shape, a_membership, b_membership)
        if self.mud_resistivity is not None:
            mud_a, mud_b = batch['a_mud'], batch['b_mud']
            interaction_a = self.mud_resistivity.signals(a, mud_a, a_pad)
            interaction_b = self.mud_resistivity.signals(b, mud_b, b_pad)
            volume = volume + self.mud_resistivity.comparison(interaction_a, interaction_b, a_membership,
                                                              b_membership, mud_a, mud_b)
        volume, region, offset_prior, offset_depths = self.region_evidence(volume, a_region_pad, b_region_pad)
        if self.multiscale_region is not None:
            ai_fine, a_fine_membership, a_fine_pad = region_membership(a_depth, a_pad, metres=1)
            bi_fine, b_fine_membership, b_fine_pad = region_membership(b_depth, b_pad, metres=1)
            fine_volume = self.comparison_embedding(a, b, a_fine_membership, b_fine_membership)
            fine_volume = fine_volume + self.mud_resistivity.comparison(
                interaction_a, interaction_b, a_fine_membership, b_fine_membership, mud_a, mud_b)
            coarse_delta, fine_delta = self.multiscale_region(volume, fine_volume, a_fine_pad, b_fine_pad)
            region = region + coarse_delta
        region = region.masked_fill(a_region_pad[:, None, :], -torch.inf)

        optional_cols = [i + len(CURVES) for i in OPTIONAL]
        common_optional = a[..., optional_cols].bool().any(1) & b[..., optional_cols].bool().any(1)
        a_fine = self.fine_encode(a, a_depth, a_pad, common_optional, a_view)
        b_fine = self.fine_encode(b, b_depth, b_pad, common_optional, b_view)
        a_fine = self.enrich_fine(a_fine, a_shape, a_pad)
        b_fine = self.enrich_fine(b_fine, b_shape, b_pad)
        if self.mud_resistivity is not None:
            a_fine = a_fine + self.mud_resistivity.fine(interaction_a)
            b_fine = b_fine + self.mud_resistivity.fine(interaction_b)
        states = self.overlap_logits(volume, region, b_fine, b_membership, b_region_pad, bi)

        q, k = F.normalize(self.query(b_fine), dim=-1), F.normalize(self.key(a_fine), dim=-1)
        fine = 8. * (q @ k.transpose(1, 2))
        fine_mass = fine.exp().masked_fill(a_pad[:, None, :], 0.) @ a_membership
        region_at_b = region.gather(1, bi[..., None].expand(-1, -1, region.shape[-1]))
        a_index = ai[:, None, :].expand_as(fine)
        depth_logits = region_at_b.gather(2, a_index) + fine - fine_mass.clamp_min(1e-12).log().gather(2, a_index)
        if self.multiscale_region is not None:
            fine_at_b = fine_delta.gather(1, bi_fine[..., None].expand(-1, -1, fine_delta.shape[2]))
            depth_logits = depth_logits + fine_at_b.gather(2, ai_fine[:, None, :].expand_as(depth_logits))
        depth_logits = depth_logits.masked_fill(a_pad[:, None, :], -torch.inf)
        if self.paired_window is not None:
            a_windows = measured_window(a, a_depth, a_pad, self.paired_window.offsets)
            b_windows = measured_window(b, b_depth, b_pad, self.paired_window.offsets)
            window_score = self.paired_window(a_windows, b_windows)
            depth_logits = depth_logits + window_score.masked_fill(b_pad[:, :, None] | a_pad[:, None, :], 0.)
        if self.depth_transition is not None:
            depth_logits = self.depth_transition(depth_logits, states, a_depth, b_depth, a_pad, b_pad)

        # These are directly supervised benefits, scaled by the 5 m penalty.
        distance_gain = depth_neighbourhood_credit(a_depth, depth_logits.dtype)
        gain = (depth_logits.softmax(dim=-1) @ distance_gain).clamp(0., 1.)
        available_a = (~a_pad[:, None, :]).expand_as(fine)
        if offset_prior is None:
            shortlist = region_at_b.topk(min(SHORTLIST, region.shape[-1]), dim=-1).indices
            available_a = available_a & ai[:, None, :, None].eq(shortlist[:, :, None, :]).any(-1)
        return WellPrediction(depth_logits, gain, states, available_a, offset_prior, offset_depths)


def overlap_targets(batch):
    valid = ~batch['b_pad']
    match = valid & batch['depth'].ne(-1.)
    after_first = match.cumsum(1).gt(0)
    before_last = match.flip(1).cumsum(1).flip(1).gt(0)
    internal = valid & ~match & after_first & before_last
    state = torch.where(match, 0, torch.where(internal, 2, 1))
    return valid, match, internal, state


def loss_terms(prediction, batch):
    valid, match, internal, state = overlap_targets(batch)
    overlap_loss = F.cross_entropy(prediction.state_logits[valid], state[valid])
    gap_logit = prediction.state_logits[..., 2] - prediction.state_logits[..., 1]
    outside = valid & ~match & ~internal
    gap_loss = .5 * (F.softplus(-gap_logit[internal]).sum() / internal.sum().clamp_min(1)
                     + F.softplus(gap_logit[outside]).sum() / outside.sum().clamp_min(1))

    if not match.any():
        return overlap_loss, overlap_loss * 0., overlap_loss * 0., gap_loss
    log_prob = prediction.depth_logits[match].log_softmax(dim=-1)
    left = log_prob.gather(1, batch['left'][match][:, None]).squeeze(1)
    right = log_prob.gather(1, batch['right'][match][:, None]).squeeze(1)
    depth_loss = -torch.lerp(left, right, batch['right_weight'][match]).mean()
    pair = match.nonzero(as_tuple=True)[0]
    candidate_depth = batch['a_depth'][pair]
    target_gain = (1. - (candidate_depth - batch['depth'][match][:, None]).abs() / 5.).clamp_min(0.)
    eligible_depths = ~batch['a_pad'][pair]
    utility_loss = F.binary_cross_entropy(prediction.gain_given_match[match][eligible_depths],
                                          target_gain[eligible_depths].to(prediction.gain_given_match.dtype))
    return overlap_loss, depth_loss, utility_loss, gap_loss


def objective(losses):
    overlap, depth, utility, gap = losses
    return overlap + depth + 2. * utility + .25 * gap


def shortlist_ranking_loss(prediction, batch):
    """Separate the best near and far candidates using the same utility as inference."""
    matched = (batch['depth'] != -1.) & ~batch['b_pad']
    distance = (batch['a_depth'][:, None, :] - batch['depth'][..., None]).abs()
    near = prediction.eligible & distance.lt(5.)
    far = prediction.eligible & distance.ge(5.)
    comparable = matched & near.any(dim=-1) & far.any(dim=-1)
    gains = prediction.gain_given_match
    best_near = gains.masked_fill(~near, -1.).amax(dim=-1)
    best_far = gains.masked_fill(~far, -1.).amax(dim=-1)
    penalty = F.relu(best_far - best_near + SHORTLIST_RANK_MARGIN)
    return penalty.masked_fill(~comparable, 0.).sum() / comparable.sum().clamp_min(1)


def decision(prediction, depth):
    possible_gain = prediction.gain_given_match.masked_fill(~prediction.eligible, -torch.inf)
    gain, index = possible_gain.max(dim=-1)
    probabilities = prediction.state_logits.softmax(dim=-1)
    margin = probabilities[..., 0] * gain - probabilities[..., 1:].sum(-1)
    return depth.gather(1, index), margin


def update(model, optimizer, batch, augmented=None, ranking_weight=0.):
    optimizer.zero_grad(set_to_none=True)
    totals = None
    for stress in (False, True):
        view = augmented if stress and augmented is not None else batch
        prediction = model(view, stress=stress)
        losses = loss_terms(prediction, view)
        combined = objective(losses)
        if ranking_weight:
            ranking = shortlist_ranking_loss(prediction, view)
            combined = combined + ranking_weight * ranking
            losses += (ranking,)
        (.5 * combined).backward()
        detached = torch.stack(losses).detach().mul(.5)
        totals = detached if totals is None else totals + detached
    optimizer.step()
    return totals


def check_model(model, pairs, device, augmented_pairs=None, batch_collate=collate, ranking_weight=0.):
    batch = to_device(batch_collate(pairs), device)
    augmented = to_device(batch_collate(augmented_pairs), device) if augmented_pairs is not None else None
    torch.cuda.reset_peak_memory_stats(device)
    losses = update(model.train(), make_optimizer(model), batch, augmented, ranking_weight)
    torch.cuda.synchronize(device)
    assert torch.isfinite(losses).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    allocated = torch.cuda.max_memory_allocated(device) / 1024**2
    reserved = torch.cuda.max_memory_reserved(device) / 1024**2
    print(f'Max training shape A={batch["a"].size(1)} B={batch["b"].size(1)}; two views + backward + AdamW '
          f'{allocated:.1f} MiB allocated, {reserved:.1f} MiB reserved.', flush=True)
    if augmented is not None:
        print(f'Augmented memory-check shape A={augmented["a"].size(1)} B={augmented["b"].size(1)}', flush=True)
    model.eval()
    with torch.no_grad():
        small = to_device(batch_collate([pairs[-1]]), device)
        a_size, b_size = small['a'].size(1), small['b'].size(1)
        single, padded = model(small), model(batch)
        torch.testing.assert_close(single.depth_logits[0], padded.depth_logits[-1, :b_size, :a_size], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(single.state_logits[0], padded.state_logits[-1, :b_size], atol=1e-4, rtol=1e-4)
        assert not (padded.eligible & batch['a_pad'][:, None, :]).any()
    return allocated, reserved


def separated_offset_coverage(prediction, batch):
    scores = prediction.offset_prior.clone()
    offsets = prediction.offset_depths
    true_offset = batch['depth'] - batch['a_depth'][:, :1] - (batch['b_depth'] - batch['b_depth'][:, :1])
    covered = torch.zeros_like(batch['b_pad'])
    for _ in range(3):
        score, index = scores.max(dim=-1)
        center = offsets[index].masked_fill(~score.isfinite(), torch.inf)
        covered |= (true_offset - center[:, None]).abs() < 5.
        scores = scores.masked_fill((offsets[None] - center[:, None]).abs() < 10., -torch.inf)
    return covered


@torch.no_grad()
def validate(model, loader, device, stress):
    model.eval()
    totals = torch.zeros(12, dtype=torch.float64, device=device)
    for raw in loader:
        batch = to_device(raw, device)
        prediction = model(batch, stress=stress)
        proposal, margin = decision(prediction, batch['a_depth'])
        accepted = proposal.masked_fill(margin <= 0., -1.)
        valid, match, internal, _ = overlap_targets(batch)
        depth = batch['depth']
        cost, missed, false = score_rows(accepted, depth)
        distance = (proposal - depth).abs()
        offset_axis = prediction.offset_prior is not None
        if offset_axis:
            covered = separated_offset_coverage(prediction, batch)
        else:
            candidate_distance = (batch['a_depth'][:, None, :] - depth[..., None]).abs()
            covered = (candidate_distance.lt(5.) & prediction.eligible).any(-1)
        loss = objective(loss_terms(prediction, batch))
        totals += torch.stack((valid.sum(), match.sum(), cost[valid].sum(), (missed & valid).sum(),
            (false & valid).sum(), (internal & false).sum(), internal.sum(), (match & distance.lt(5.)).sum(),
            (match & covered).sum(),
            distance[match].clamp(max=5.).sum(), loss * valid.sum(),
            (match & distance.lt(5.) & accepted.ne(-1.)).sum()))
    n, t, depth, missed, false, inner_false, inner, near, cover, oracle, loss, accepted_near = totals.cpu().tolist()
    return dict(curves='GR/RES/RESS' if stress else 'original', rows=int(n), score_m=(depth+5.*(missed+false))/n,
                wrong_depth_m=depth/n, missed_matches=int(missed), false_matches=int(false),
                internal_false_matches=int(inner_false), internal_no_match_rows=int(inner), within_5m=near/t,
                shortlist_coverage_5m=None if offset_axis else cover/t,
                separated_offset_coverage_5m=cover/t if offset_axis else None,
                proposal_oracle_m=oracle/n, val_loss=loss/n, accepted_near=int(accepted_near))


def make_mud_model(local_transition=False, paired_window=False, multiscale_region=False, dropout=.1):
    model = JointRegionTransformer(mud_resistivity_view=True, dropout=dropout)
    if local_transition:
        from well_log_local_transition import LocalDepthTransition

        model.depth_transition = LocalDepthTransition()
    if paired_window:
        from well_log_paired_window import PairedWindowComparison

        model.paired_window = PairedWindowComparison()
    if multiscale_region:
        from multiscale_region import MultiscaleRegionEvidence

        model.multiscale_region = MultiscaleRegionEvidence(dropout)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--zip', type=Path, default=Path.home() / 'Downloads' / 'math482-well-correlation-2026.zip')
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--train-seed', type=int, default=SPLIT_SEED)
    parser.add_argument('--dropout', type=float, default=.1, help='Transformer dropout rate for the two-scale model.')
    augmentation = parser.add_mutually_exclusive_group()
    augmentation.add_argument('--local-depth-warp', action='store_true',
                              help='Locally stretch and compress training A depths while preserving their labels.')
    augmentation.add_argument('--measurement-shift', action='store_true',
                              help='Shift GR and the common log-resistivity level in one training well.')
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument('--well-augmentation', action='store_true', help='Transform real pairs in the core-only view and add well-scale features.')
    variants.add_argument('--offset-axis', action='store_true', help='Use every feasible signed offset and local within-well shape.')
    variants.add_argument('--local-shape', action='store_true', help='Add local within-well shape to the reference architecture only.')
    variants.add_argument('--mud-resistivity', action='store_true', help='Add measured resistivity interactions and ordered LAS mud types.')
    variants.add_argument('--local-transition', action='store_true', help='Add learned adjacent-row A-depth support to the mud/resistivity model.')
    variants.add_argument('--shortlist-ranking', action='store_true',
                          help='Train the mud/resistivity model with a near-versus-far shortlist margin.')
    variants.add_argument('--paired-window', action='store_true',
                          help='Compare the two wells directly at fixed offsets around every depth candidate.')
    variants.add_argument('--full-resolution', action='store_true',
                          help='Train a three-stage bidirectional Transformer over all measured depths.')
    variants.add_argument('--multiscale-region', action='store_true',
                          help='Fuse a 2 m comparison map with learned attention over a 1 m grid.')
    args = parser.parse_args()
    if not 0. <= args.dropout < 1.:
        parser.error('--dropout must be in [0, 1).')
    if args.dropout != .1 and not args.multiscale_region:
        parser.error('Use --multiscale-region to set a different dropout rate.')
    if args.local_depth_warp and not args.multiscale_region:
        parser.error('--local-depth-warp requires --multiscale-region.')
    if args.measurement_shift and not args.multiscale_region:
        parser.error('--measurement-shift requires --multiscale-region.')
    if args.weights is None:
        suffix = next((name for enabled, name in ((args.offset_axis, '_offset_axis'),
                                                  (args.well_augmentation, '_well_aug'),
                                                  (args.local_shape, '_local_shape'),
                                                  (args.mud_resistivity, '_mud_resistivity'),
                                                  (args.local_transition, '_local_transition'),
                                                  (args.shortlist_ranking, '_shortlist_ranking'),
                                                  (args.paired_window, '_paired_window'),
                                                  (args.full_resolution, '_full_resolution'),
                                                  (args.multiscale_region, '_multiscale_region')) if enabled), '')
        if args.dropout != .1:
            suffix += f'_dropout{args.dropout:g}'
        if args.local_depth_warp:
            suffix += '_local_warp'
        if args.measurement_shift:
            suffix += '_measurement_shift'
        args.weights = Path(__file__).with_name(f'joint_region{suffix}_fixed40_weights.pt')
    history_path = args.weights.with_suffix('.csv')
    comparison_path = args.weights.with_name(args.weights.stem.removesuffix('_weights') + '_comparison.csv')
    for path in (args.weights, history_path, comparison_path):
        if path.exists():
            raise FileExistsError(path)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    configure_reproducibility(args.train_seed)
    device = select_device('cuda')
    dataset = prepare(args.zip)
    add_meter_features(dataset)
    strain_limit = None
    if args.local_depth_warp:
        print('Hypothesis: mild local strain in training reduces far depth choices where a near candidate exists, '
              'especially on pairs with shift IQR above 5 m.', flush=True)
        strain_limit = fit_local_depth_warp(dataset.train)
        print(f'Train-only strain bound +/-{strain_limit:.2%}; probability {LOCAL_WARP_PROBABILITY:.0%}.', flush=True)
    if args.measurement_shift:
        print('Hypothesis: training-only level shifts improve the score and reduce far choices when a near candidate '
              'is present, especially for different-company pairs using only GR/RES/RESS.', flush=True)
        shift_limits = fit_measurement_shift(dataset.train, dataset.scale)
        print(f'Train-only GR shift +/-{shift_limits.gr_api:.4f} API; common log10(RES/RESS) level shift '
              f'+/-{shift_limits.resistivity_log10:.4f}; probability {LEVEL_SHIFT_PROBABILITY:.0%}.', flush=True)
    use_mud = (args.mud_resistivity or args.local_transition or args.shortlist_ranking or args.paired_window
               or args.full_resolution or args.multiscale_region)
    batch_collate = collate_mud if use_mud else collate
    ranking_weight = float(args.shortlist_ranking)
    if args.offset_axis:
        from well_log_offset_transformer import OffsetTransformer

        make_model = OffsetTransformer
        print('Hypothesis: a full signed offset axis with local within-well shapes improves three-curve '
              'depth ranking and the score at the same false-match count. No offset interval is truncated.', flush=True)
    elif args.well_augmentation:
        print('Hypothesis: transforming real training pairs in the core-only view and representing within-well shape '
              'improves three-curve depth ranking and generalization to large relative shifts.', flush=True)
        ranges = fit_perturbations(dataset.train, dataset.scale)
        print(f'Train-only perturbation ranges: {ranges}', flush=True)
        def make_model():
            return JointRegionTransformer(well_view=True)
    elif args.local_shape:
        print('Hypothesis: local median/IQR shape alone improves three-curve depth ranking and the score '
              'at the same false-match count on the reference architecture.', flush=True)

        def make_model():
            return JointRegionTransformer(local_shape_view=True)
    elif args.full_resolution:
        from well_log_full_resolution import FullResolutionWellTransformer

        print('Hypothesis: three stages of bidirectional full-resolution well attention turn more remote '
              'proposals into near proposals on the same validation rows, using a score over every measured A depth.',
              flush=True)
        statistics = fit_interaction_scale(dataset)

        def make_model():
            model = FullResolutionWellTransformer()
            model.mud_resistivity.load_statistics(statistics)
            return model
    elif use_mud:
        if args.local_transition:
            print('Hypothesis: learned support from adjacent B rows increases accepted predictions within 5 m '
                  'on validation pairs with shift IQR above 5 m, using the same three-region shortlist.', flush=True)
        elif args.shortlist_ranking:
            print('Hypothesis: a training-only margin between the best near and far shortlist utilities '
                  'reduces far selections when a near candidate exists.', flush=True)
            print(f'Shortlist ranking weight {ranking_weight:.1f}, utility margin {SHORTLIST_RANK_MARGIN:.2f}, '
                  f'{SHORTLIST} regions, 5 m cutoff.', flush=True)
        elif args.paired_window:
            print('Hypothesis: direct GR/RES/RESS window comparisons at physical offsets reduce far selections '
                  'when a near candidate exists, using the same three-region shortlist and original loss.', flush=True)
            print('Compared windows: ±1 m and ±4 m; shared readings, correlation, level, RMSE and spread.', flush=True)
        elif args.multiscale_region:
            if args.measurement_shift:
                print('Only measured GR and resistivity levels are augmented on the existing two-scale model.', flush=True)
            elif args.local_depth_warp:
                print('Only the training depth coordinates are augmented on the existing two-scale model.', flush=True)
            elif args.dropout != .1:
                print('Hypothesis: increasing dropout reduces the generalization gap while improving or preserving '
                      'both validation scores and near-candidate ranking.', flush=True)
            else:
                print('Hypothesis: cross-scale 1 m and 2 m A/B evidence improves depth ranking on validation rows '
                      'covered by both models, without increasing the physical size of the shortlist.', flush=True)
            print('The 1 m grid receives 2 m context and its pooled scores feed back to the 2 m shortlist.',
                  flush=True)
        else:
            print('Hypothesis: direct log-resistivity interactions conditioned on ordered mud types improve '
                  'three-curve depth ranking and the score at the same false-match count.', flush=True)
        statistics = fit_interaction_scale(dataset)
        print(f'Train-only mud log-ratio medians (unknown fallback, OIL, WATER): {statistics["mud_ratio_center"]}', flush=True)

        def make_model():
            model = make_mud_model(args.local_transition, args.paired_window, args.multiscale_region,
                                   dropout=args.dropout)
            model.mud_resistivity.load_statistics(statistics)
            return model
    else:
        print('Hypothesis: core-first paired training, physical-depth windows and joint utility/overlap supervision '
              'improve depth and rejection together, including with only GR/RES/RESS.', flush=True)
        make_model = JointRegionTransformer
    model = make_model().to(device)
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    attention_groups = (getattr(model, name, None) for name in ('blocks', 'diagonal', 'pair_context', 'overlap_encoder'))
    attention = sum(p.numel() for group in attention_groups
                    if group is not None for p in group.parameters() if p.requires_grad)
    if args.multiscale_region:
        attention += sum(p.numel() for p in model.multiscale_region.fine_attention.parameters() if p.requires_grad)
    print(f'{parameters:,} trainable parameters; {attention:,} in the Transformer components.', flush=True)
    print(f'Transformer dropout {args.dropout:.2f}.', flush=True)
    assert parameters <= 100_000 and attention > parameters / 2
    a_max = max(dataset.train, key=lambda p: len(p.a.depth))
    b_max = max(dataset.train, key=lambda p: len(p.b.depth))
    shortest = min(dataset.train, key=lambda p: len(p.b.depth))
    smoke = [a_max, b_max, a_max, shortest]
    augmented_smoke = None
    if args.well_augmentation:
        smoke_rng = np.random.default_rng(SPLIT_SEED)
        augmented_smoke = [perturb_pair(pair, ranges, dataset.scale, smoke_rng, extreme=True) for pair in smoke]
    if args.local_depth_warp:
        smoke_rng = np.random.default_rng(args.train_seed)
        smoke = [warp_reference_depth(pair, strain_limit, smoke_rng) for pair in smoke]
    if args.measurement_shift:
        smoke_rng = np.random.default_rng(args.train_seed)
        smoke = [shift_measurement_levels(pair, shift_limits, dataset.scale, smoke_rng) for pair in smoke]
    allocated, reserved = check_model(model, smoke, device, augmented_smoke, batch_collate=batch_collate,
                                      ranking_weight=ranking_weight)
    del model
    torch.cuda.empty_cache()
    configure_reproducibility(args.train_seed)
    model = make_model().to(device)
    optimizer = make_optimizer(model)
    print(f'RTX training with cuDNN deterministic={torch.backends.cudnn.deterministic}; '
          f'benchmark={torch.backends.cudnn.benchmark}', flush=True)
    augmentation_rng = np.random.default_rng(np.random.SeedSequence([SPLIT_SEED, 4]))
    warp_rng = np.random.default_rng(np.random.SeedSequence([args.train_seed, 5]))
    level_rng = np.random.default_rng(np.random.SeedSequence([args.train_seed, 6]))

    def training_views(pairs):
        if args.measurement_shift:
            selected = level_rng.random(len(pairs)) < LEVEL_SHIFT_PROBABILITY
            changed = [shift_measurement_levels(pair, shift_limits, dataset.scale, level_rng) if augment else pair
                       for pair, augment in zip(pairs, selected)]
            return batch_collate(changed), None, int(selected.sum())
        if args.local_depth_warp:
            selected = warp_rng.random(len(pairs)) < LOCAL_WARP_PROBABILITY
            changed = [warp_reference_depth(pair, strain_limit, warp_rng) if augment else pair
                       for pair, augment in zip(pairs, selected)]
            return batch_collate(changed), None, sum(new is not old for new, old in zip(changed, pairs))
        if not args.well_augmentation:
            return batch_collate(pairs), None, 0
        selected = augmentation_rng.random(len(pairs)) < AUGMENT_PROBABILITY
        changed = [perturb_pair(pair, ranges, dataset.scale, augmentation_rng) if augment else pair
                   for pair, augment in zip(pairs, selected)]
        return collate(pairs), collate(changed), int(selected.sum())

    train = DataLoader(dataset.train, batch_size=4, collate_fn=training_views, shuffle=True,
                       generator=torch.Generator().manual_seed(args.train_seed))
    val = DataLoader(dataset.validation, batch_size=4, collate_fn=batch_collate)
    history, best_score = [], float('inf')
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, 41):
        model.train()
        stats = torch.zeros(5 if ranking_weight else 4, device=device)
        augmented_pairs = 0
        for raw, augmented, count in train:
            changed = to_device(augmented, device) if augmented is not None else None
            stats += update(model, optimizer, to_device(raw, device), changed, ranking_weight)
            augmented_pairs += count
        losses = (stats / len(train)).cpu().tolist()
        original = validate(model, val, device, stress=False)
        stress = validate(model, val, device, stress=True)
        history.append(dict(epoch=epoch, updates=epoch * len(train), elapsed_s=time.perf_counter()-started,
            augmented_core_pairs=augmented_pairs if args.well_augmentation else 0,
            train_overlap=losses[0], train_depth=losses[1], train_utility=losses[2], train_gap=losses[3],
            **original, **{f'three_{key}': value for key, value in stress.items()}))
        if args.local_depth_warp:
            history[-1]['warped_training_pairs'] = augmented_pairs
        if args.measurement_shift:
            history[-1]['level_shifted_training_pairs'] = augmented_pairs
        if ranking_weight:
            history[-1]['train_shortlist_ranking'] = losses[4]
        print(f'Epoch {epoch:02d} | normal {original["score_m"]:.4f} | three {stress["score_m"]:.4f} | '
              f'inner false {original["internal_false_matches"]}/{stress["internal_false_matches"]}', flush=True)
        if original['score_m'] < best_score:
            best_score, best_epoch = original['score_m'], epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    run_peak = torch.cuda.max_memory_reserved(device) / 1024**2
    model.load_state_dict(best_state)
    comparison = pd.DataFrame([validate(model, val, device, stress) for stress in (False, True)])
    comparison.insert(0, 'selected_epoch', best_epoch)
    comparison['subset'] = 'all'
    comparison['parameters'] = parameters
    comparison['updates'] = history[-1]['updates']
    comparison['training_s'] = history[-1]['elapsed_s']
    comparison['hardware'] = torch.cuda.get_device_name(device)
    comparison['seed'] = args.train_seed
    comparison['split_seed'] = SPLIT_SEED
    comparison['dropout'] = args.dropout
    comparison['smoke_peak_allocated_mib'] = allocated
    comparison['smoke_peak_reserved_mib'] = reserved
    comparison['run_peak_reserved_mib'] = run_peak
    comparison['augmented_core_pairs'] = sum(row['augmented_core_pairs'] for row in history)
    if args.local_depth_warp:
        comparison['warped_training_pairs'] = sum(row['warped_training_pairs'] for row in history)
        comparison['warp_probability'] = LOCAL_WARP_PROBABILITY
        comparison['warp_strain_limit'] = strain_limit
    if args.measurement_shift:
        comparison['level_shifted_training_pairs'] = sum(row['level_shifted_training_pairs'] for row in history)
        comparison['level_shift_probability'] = LEVEL_SHIFT_PROBABILITY
        comparison['gr_shift_api'] = shift_limits.gr_api
        comparison['resistivity_shift_log10'] = shift_limits.resistivity_log10
    if ranking_weight:
        comparison['shortlist_ranking_weight'] = ranking_weight
        comparison['shortlist_ranking_margin'] = SHORTLIST_RANK_MARGIN
    with args.weights.open('xb') as file:
        torch.save(best_state, file)
    pd.DataFrame(history).to_csv(history_path, mode='x', index=False)
    comparison.to_csv(comparison_path, mode='x', index=False)
    print(comparison.round(6).to_string(index=False))


if __name__ == '__main__':
    main()
