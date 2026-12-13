"""Build measured resistivity interactions and condition them on supplied LAS mud types."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from baseline import CURVES, METER_CURVES, collate


MUD_INDEX = {'OIL': 1, 'WATER': 2}
GR, RES, RESS = METER_CURVES
LOG_CURVES = [RES, RESS]
NUM_CURVES = len(CURVES)


def collate_mud(pairs):
    batch = collate(pairs)
    for side in ('a', 'b'):
        types = [getattr(pair, side).mud_type for pair in pairs]
        batch[f'{side}_mud'] = torch.tensor([MUD_INDEX.get((mud or '').strip().upper(), 0) for mud in types])
    return batch


def fit_interaction_scale(prepared):
    log_center = prepared.center[LOG_CURVES]
    log_scale = prepared.scale[LOG_CURVES]
    signals = []
    by_mud = {key: [] for key in MUD_INDEX}
    for pair in prepared.train:
        for well in (pair.a, pair.b):
            tokens = well.features.numpy()
            observed = tokens[:, [curve + NUM_CURVES for curve in LOG_CURVES]].astype(bool).all(axis=1)
            if not observed.any():
                continue
            logs = tokens[observed][:, LOG_CURVES] * log_scale + log_center
            ratio = logs[:, 1] - logs[:, 0]
            signals.append(np.column_stack((logs.mean(axis=1), ratio)))
            mud = (well.mud_type or '').strip().upper()
            if mud in by_mud:
                by_mud[mud].append(float(np.median(ratio)))

    low, center, high = np.quantile(np.concatenate(signals), [.25, .5, .75], axis=0)
    scale = high - low
    if not np.isfinite(scale).all() or (scale <= 0.).any():
        raise ValueError('Invalid training IQR for measured resistivity interactions')
    mud_centers = np.array([center[1]] * (1 + len(MUD_INDEX)))
    for name, i in MUD_INDEX.items():
        if by_mud[name]:
            mud_centers[i] = np.median(by_mud[name])
    return dict(log_center=log_center, log_scale=log_scale, interaction_center=center,
                interaction_scale=scale, mud_ratio_center=mud_centers)


class MudResistivityView(nn.Module):
    def __init__(self, width, fine_width):
        super().__init__()
        self.register_buffer('log_center', torch.zeros(2))
        self.register_buffer('log_scale', torch.ones(2))
        self.register_buffer('interaction_center', torch.zeros(2))
        self.register_buffer('interaction_scale', torch.ones(2))
        self.register_buffer('mud_ratio_center', torch.zeros(1 + len(MUD_INDEX)))
        self.a_b_gate = nn.Linear(2 * (1 + len(MUD_INDEX)), width, bias=False)
        self.coarse_projection = nn.Sequential(nn.Linear(16, width, bias=False), nn.GELU(), nn.Linear(width, width, bias=False))
        self.fine_projection = nn.Sequential(nn.Linear(8, fine_width, bias=False), nn.GELU(),
                                             nn.Linear(fine_width, fine_width, bias=False))

    def load_statistics(self, statistics):
        for key, value in statistics.items():
            buffer = getattr(self, key)
            buffer.copy_(torch.as_tensor(value, dtype=buffer.dtype))

    def signals(self, tokens, mud, padding):
        observed = tokens[..., [curve + NUM_CURVES for curve in LOG_CURVES]].bool().all(dim=-1) & ~padding
        logs = tokens[..., LOG_CURVES] * self.log_scale + self.log_center
        mean, ratio = logs.mean(dim=-1), logs[..., 1] - logs[..., 0]
        adjusted = (ratio - self.mud_ratio_center[mud, None]) / self.interaction_scale[1]
        standardized = (torch.stack((mean, ratio), dim=-1) - self.interaction_center) / self.interaction_scale
        values = torch.cat((tokens[..., GR:GR + 1], standardized, adjusted[..., None]), dim=-1)
        masks = torch.cat(((tokens[..., GR + NUM_CURVES].bool() & ~padding)[..., None],
                           observed[..., None].expand(-1, -1, 3)), dim=-1)
        return values.masked_fill(~masks, 0.), masks.to(values.dtype)

    @staticmethod
    def pool(signals, membership):
        values, masks = signals
        transposed = membership.transpose(1, 2)
        count = transposed @ masks
        return (transposed @ values) / count.clamp_min(1.), count / membership.sum(1).clamp_min(1.)[..., None]

    def comparison(self, a, b, membership_a, membership_b, mud_a, mud_b):
        a_values, a_masks = self.pool(a, membership_a)
        b_values, b_masks = self.pool(b, membership_b)
        shared = (b_masks[:, :, None] * a_masks[:, None]).sqrt()
        difference = b_values[:, :, None] - a_values[:, None]
        agreement = b_values.tanh()[:, :, None] * a_values.tanh()[:, None]
        activation = self.coarse_projection(torch.cat((difference.tanh() * shared, difference.abs().log1p() * shared,
                                                        agreement * shared, shared), dim=-1))
        direction = torch.cat((F.one_hot(mud_a, num_classes=1 + len(MUD_INDEX)),
                               F.one_hot(mud_b, num_classes=1 + len(MUD_INDEX))), dim=-1).to(activation.dtype)
        known = (mud_a.ne(0) & mud_b.ne(0))[:, None]
        gate = 1. + .5 * self.a_b_gate(direction).tanh() * known
        return activation * gate[:, None, None] * shared[..., 2:3].gt(0.)

    def fine(self, signals):
        values, masks = signals
        return self.fine_projection(torch.cat((values, masks), dim=-1)) * masks[..., 2:3]
