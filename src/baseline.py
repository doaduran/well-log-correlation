"""Well log correlation baseline and its attention and convolution variants.

The default command reads the original ZIP and runs an end-to-end check without
updating model weights. Training requires --epochs (3 for a short run or 20 for
the baseline) or --fixed-epochs for a run without early stopping. The code uses
Python 3.12, NumPy, pandas and PyTorch.
"""

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
import random
import re
import time
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader


CURVES = ('GR', 'CALI', 'RHOB', 'NPHI', 'DT', 'RES', 'RESS')
RESISTIVITY = {'RES', 'RESS'}
OPTIONAL = [CURVES.index(c) for c in ('CALI', 'RHOB', 'NPHI', 'DT')]
FEATURE_COUNT = 2 * len(CURVES) + 1
METER_CURVES = [CURVES.index(c) for c in ('GR', 'RES', 'RESS')]
METER_OFFSETS = (-1., 1., -4., 4.)
SLOPE_COUNT = len(METER_CURVES) * len(METER_OFFSETS)
METER_FEATURE_COUNT = FEATURE_COUNT + 2 * SLOPE_COUNT
WELL_VIEW_FEATURE_COUNT = 2 * len(METER_CURVES)
WELL_VIEW_MIN_READINGS = 20
WELL_VIEW_MIN_IQR = .25  # The original channels are already in training-IQR units.
OPTIONAL_DROP_PROBABILITY = .5
SYNTHETIC_PAIR_PROBABILITY = .25
SYNTHETIC_STEP_TICKS = (3_048, 5_000)
HARD_NEGATIVE_WEIGHT = .5
HARD_NEGATIVE_COUNT = 3
HARD_NEGATIVE_MIN_DISTANCE = 10.
A_CROP_PROBABILITY = .5
A_CROP_RANGE_M = (3., 8.)
REGION_WIDTH_M = 4.
LAS_NAME = re.compile(r'(train|evaluation)/pair_(\d+)_(A|B)\.las')
HEADER_FIELD = re.compile(r'^\s*([A-Z0-9_]+)\s*\.([^\s:]*)\s*([^:]*):')
LABEL_TOLERANCE_M = 0.005  # Training labels have two decimal places.
MIN_IQR = 1e-8
SPLIT_SEED = 482


@dataclass
class Well:
    metadata: dict
    values: pd.DataFrame

    @property
    def depth(self):
        return self.values['DEPT'].to_numpy()


def read_las(text):
    """Parse the same LAS 2.0 layout used in the EDA notebook."""
    section = ''
    metadata, columns, rows = {}, [], []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('~'):
            section = line[1].upper()
            continue
        if section == 'A':
            if len(line.split()) != len(columns):
                raise ValueError(f'Unexpected column count in LAS row: {line}')
            rows.append(line)
            continue
        match = HEADER_FIELD.match(line)
        if match:
            key, _, value = match.groups()
            if section == 'C':
                columns.append(key)
            else:
                metadata[key] = value.strip()
    if metadata.get('WRAP') != 'NO' or not columns or columns[0] != 'DEPT' or not rows:
        raise ValueError('Unexpected LAS layout')
    if len(columns) != len(set(columns)) or set(columns) - {'DEPT', *CURVES}:
        raise ValueError(f'Unexpected LAS curves: {columns}')
    values = np.loadtxt(StringIO('\n'.join(rows)), ndmin=2)
    well = Well(metadata, pd.DataFrame(values, columns=columns))
    if not np.isfinite(well.depth).all() or not (np.diff(well.depth) > 0).all():
        raise ValueError('Depths must be finite and strictly increasing')
    return well


def read_dataset(zip_path):
    wells = {}
    with ZipFile(zip_path) as archive:
        for name in archive.namelist():
            match = LAS_NAME.fullmatch(name)
            if match:
                split, pair_id, side = match.groups()
                key = split, int(pair_id), side
                if key in wells:
                    raise ValueError(f'Duplicate LAS file for {key}')
                try:
                    wells[key] = read_las(archive.read(name).decode('utf-8'))
                except ValueError as exc:
                    raise ValueError(f'{name}: {exc}') from exc
        with archive.open('train_labels.csv') as file:
            labels = pd.read_csv(file, keep_default_na=False)
        with archive.open('sample_submission.csv') as file:
            sample = pd.read_csv(file)
    labels['no_match'] = labels['match_depth_m'].eq('')
    targets = pd.to_numeric(labels['match_depth_m'].mask(labels['no_match']), errors='raise')
    if not np.isfinite(targets[~labels['no_match']]).all():
        raise ValueError('The label file contains a non-finite depth')
    labels['target'] = targets.fillna(-1)
    return wells, labels, sample


def split_train_pairs(wells, labels):
    """Allocate 60 validation pairs across the joint coverage and label strata."""
    strata = defaultdict(list)
    for pair_id, group in labels.groupby('pair_id', sort=True):
        a = wells['train', pair_id, 'A']
        b = wells['train', pair_id, 'B']
        shared = len(set(CURVES) & set(a.values) & set(b.values))
        coverage = 0 if shared <= 3 else 1 if shared <= 5 else 2
        no_match = group['no_match'].mean()
        label_group = 0 if no_match == 0 else 1 if no_match <= .30 else 2
        strata[coverage, label_group].append(int(pair_id))
    sizes = np.array([len(strata[key]) for key in sorted(strata)])
    if sizes.sum() != 300:
        raise ValueError(f'Expected 300 training pairs. Found {sizes.sum()}.')
    quotas = sizes * 60 / sizes.sum()
    counts = np.floor(quotas).astype(int)
    remaining = 60 - counts.sum()
    counts[np.argsort(-(quotas - counts), kind='stable')[:remaining]] += 1
    rng = np.random.default_rng(SPLIT_SEED)
    train_ids, validation_ids = [], []
    summary = []
    for (coverage, label_group), count in zip(sorted(strata), counts):
        ids = rng.permutation(strata[coverage, label_group]).tolist()
        validation_ids.extend(ids[:count])
        train_ids.extend(ids[count:])
        summary.append({'shared_curves': ('3', '4–5', '6–7')[coverage],
                        'no_match_rate': ('0%', '0–30%', '>30%')[label_group],
                        'train': len(ids) - count, 'validation': int(count)})
    assert len(train_ids) == 240 and len(validation_ids) == 60
    assert not (set(train_ids) & set(validation_ids))
    return sorted(train_ids), sorted(validation_ids), pd.DataFrame(summary)


def transform_readings(well, key, anomalies):
    values = np.full((len(well.depth), len(CURVES)), np.nan, dtype=np.float64)
    null = float(well.metadata['NULL'])
    for i, curve in enumerate(CURVES):
        if curve not in well.values:
            continue
        raw = well.values[curve].to_numpy()
        valid = np.isfinite(raw) & (raw != null)
        unexpected = ~np.isfinite(raw) & (raw != null)
        if curve in RESISTIVITY:
            unexpected |= valid & (raw <= 0)
            valid &= raw > 0
        for row in np.flatnonzero(unexpected):
            anomalies.append((key, curve, int(row), well.depth[row], raw[row]))
        recorded = raw[valid]
        if curve in RESISTIVITY:
            recorded = np.log10(recorded)
        elif curve == 'CALI':
            recorded = recorded - float(well.metadata['BS'])
        values[valid, i] = recorded
    return values


def fit_scale(transformed, train_ids):
    train_values = [transformed['train', pair_id, side] for pair_id in train_ids for side in ('A', 'B')]
    joined = np.concatenate(train_values, axis=0)
    center, scale = np.zeros(len(CURVES)), np.ones(len(CURVES))
    for index, curve in enumerate(CURVES):
        if curve == 'CALI':
            continue
        readings = joined[np.isfinite(joined[:, index]), index]
        if not len(readings):
            raise ValueError(f'No valid training measurements for {curve}')
        q25, median, q75 = np.quantile(readings, [.25, .50, .75])
        iqr = q75 - q25
        if not np.isfinite(iqr) or iqr <= MIN_IQR:
            raise ValueError(f'{curve}: train IQR is too small or non-finite ({iqr})')
        center[index], scale[index] = median, iqr
    return center, scale


@dataclass
class WellInput:
    features: torch.Tensor
    depth: torch.Tensor
    mud_type: str | None = None


def make_well_input(well, transformed, center, scale):
    observed = np.isfinite(transformed)
    values = np.zeros_like(transformed)
    row, col = np.where(observed)
    values[row, col] = (transformed[row, col] - center[col]) / scale[col]
    relative_depth = (well.depth - well.depth[0]) / 100.
    features = np.column_stack((values, observed, relative_depth)).astype(np.float32)
    if features.shape[1] != FEATURE_COUNT or not np.isfinite(features).all():
        raise ValueError('Invalid model features after scaling')
    return WellInput(torch.from_numpy(features), torch.from_numpy(well.depth.copy()), well.metadata.get('MUDT'))


@dataclass
class Targets:
    depth: torch.Tensor
    left: torch.Tensor
    right: torch.Tensor
    right_weight: torch.Tensor


def make_targets(a_depth, label_depth):
    label_depth = np.asarray(label_depth, dtype=np.float64)
    known = label_depth != -1
    values = label_depth[known]
    if ((values < a_depth[0] - LABEL_TOLERANCE_M) | (values > a_depth[-1] + LABEL_TOLERANCE_M)).any():
        raise ValueError('A labelled match is outside the LAS range and rounding tolerance')
    values = values.clip(a_depth[0], a_depth[-1])
    right = np.searchsorted(a_depth, values, side='left')
    exact = a_depth[right] == values
    left = np.where(exact, right, right - 1)
    weight = np.zeros_like(values)
    np.divide(values - a_depth[left], a_depth[right] - a_depth[left], out=weight, where=~exact)
    left_full = np.full(label_depth.shape, -1, dtype=np.int64)
    right_full = left_full.copy()
    weight_full = np.zeros(label_depth.shape, dtype=np.float32)
    left_full[known], right_full[known], weight_full[known] = left, right, weight
    return Targets(torch.from_numpy(label_depth.copy()), torch.from_numpy(left_full),
                   torch.from_numpy(right_full), torch.from_numpy(weight_full))


@dataclass
class Pair:
    pair_id: int
    a: WellInput
    b: WellInput
    target: Targets | None


@dataclass
class Prepared:
    train: list[Pair]
    validation: list[Pair]
    evaluation: list[Pair]
    summary: pd.DataFrame
    center: np.ndarray
    scale: np.ndarray
    anomalies: list


def prepare(zip_path):
    wells, labels, sample = read_dataset(zip_path)
    train_ids, validation_ids, summary = split_train_pairs(wells, labels)
    anomalies = []
    transformed = {key: transform_readings(well, key, anomalies) for key, well in wells.items()}
    center, scale = fit_scale(transformed, train_ids)
    inputs = {key: make_well_input(well, transformed[key], center, scale) for key, well in wells.items()}
    if not np.array_equal(sample['id'].to_numpy(), np.arange(1, len(sample) + 1)):
        raise ValueError('Unexpected ID order in the sample submission')
    pairs = {}
    for split, table in [('train', labels), ('evaluation', sample)]:
        seen = set()
        for pair_id, rows in table.groupby('pair_id', sort=False):
            pair_id = int(pair_id)
            seen.add(pair_id)
            a, b = (inputs[split, pair_id, side] for side in ('A', 'B'))
            if not np.array_equal(b.depth.numpy(), rows['depth_m'].to_numpy()):
                raise ValueError(f'{split} pair {pair_id}: B depths differ between the LAS and CSV')
            target = make_targets(a.depth.numpy(), rows['target'].to_numpy()) if split == 'train' else None
            pairs[split, pair_id] = Pair(pair_id, a, b, target)
        a_ids = {pid for kind, pid, side in inputs if kind == split and side == 'A'}
        b_ids = {pid for kind, pid, side in inputs if kind == split and side == 'B'}
        if seen != a_ids or seen != b_ids:
            raise ValueError(f'{split}: pair IDs differ between the LAS and CSV')
    evaluation = [pairs['evaluation', pair_id] for pair_id in sorted(sample['pair_id'].unique())]
    return Prepared([pairs['train', x] for x in train_ids], [pairs['train', x] for x in validation_ids],
                    evaluation, summary, center, scale, anomalies)


def meter_shape_features(well):
    """Compute slopes from this sample to measured neighbours at fixed offsets."""
    depth = well.depth.numpy()
    x = well.features.numpy()
    values = x[:, METER_CURVES]
    observed = x[:, np.array(METER_CURVES) + len(CURVES)].astype(bool)
    slopes = np.zeros((len(x), SLOPE_COUNT), dtype=np.float32)
    observed_slopes = np.zeros_like(slopes)
    if len(depth) < 2:
        return torch.from_numpy(np.concatenate((slopes, observed_slopes), axis=1))

    row = np.arange(len(depth))
    missing_prefix = np.vstack((np.zeros((1, len(METER_CURVES)), dtype=np.int64), np.cumsum(~observed, axis=0)))
    # LAS depth has four decimal places. The nearest grid point may be half a step away.
    tolerance_m = np.median(np.diff(depth)) / 2 + .00011
    for i, offset in enumerate(METER_OFFSETS):
        requested = depth + offset
        right = np.searchsorted(depth, requested).clip(0, len(depth) - 1)
        left = (right - 1).clip(0)
        neighbour = np.where(abs(depth[left] - requested) < abs(depth[right] - requested), left, right)
        distance = depth[neighbour] - depth
        reached = (abs(distance - offset) <= tolerance_m) & (distance * offset > 0)
        start, stop = np.minimum(row, neighbour), np.maximum(row, neighbour)
        continuous = (missing_prefix[stop + 1] - missing_prefix[start]) == 0
        valid = continuous & reached[:, None]
        rate = np.zeros_like(values)
        np.divide(values[neighbour] - values, distance[:, None], out=rate, where=valid)
        columns = slice(i * len(METER_CURVES), (i + 1) * len(METER_CURVES))
        slopes[:, columns], observed_slopes[:, columns] = rate, valid
    return torch.from_numpy(np.concatenate((slopes, observed_slopes), axis=1))


def add_meter_features(prepared):
    for pair in (*prepared.train, *prepared.validation, *prepared.evaluation):
        for well in (pair.a, pair.b):
            assert well.features.shape[1] == FEATURE_COUNT
            well.features = append_meter_features(well)


def append_meter_features(well):
    return torch.cat((well.features[:, :-1], meter_shape_features(well), well.features[:, -1:]), dim=1)


def append_well_view(well):
    """Add a fixed, masked median/IQR view of the core curves for this input."""
    x = well.features.numpy()
    values = x[:, METER_CURVES]
    observed = x[:, np.array(METER_CURVES) + len(CURVES)].astype(bool)
    normalized = np.zeros_like(values)
    mask = np.zeros_like(normalized)
    for col, valid in enumerate(observed.T):
        if valid.sum() < WELL_VIEW_MIN_READINGS:
            continue
        readings = values[valid, col]
        low, center, high = np.quantile(readings, [.25, .5, .75])
        iqr = high - low
        if iqr < WELL_VIEW_MIN_IQR:
            continue
        normalized[valid, col] = (readings - center) / iqr
        mask[valid, col] = 1.
    view = torch.from_numpy(np.concatenate((normalized, mask), axis=1))
    return torch.cat((well.features[:, :-1], view, well.features[:, -1:]), dim=1)


def add_well_views(prepared):
    for pair in (*prepared.train, *prepared.validation, *prepared.evaluation):
        for well in (pair.a, pair.b):
            assert well.features.shape[1] == METER_FEATURE_COUNT
            well.features = append_well_view(well)


def restore_well_views(well, feature_count):
    if feature_count > FEATURE_COUNT:
        well.features = append_meter_features(well)
    if feature_count > METER_FEATURE_COUNT:
        well.features = append_well_view(well)
    return well


def crop_reference(pair, from_top, metres, label_tolerance=LABEL_TOLERANCE_M):
    """Shorten A at one end and relabel B against the shortened reference."""
    if pair.target is None:
        raise ValueError('Reference cropping requires labelled training pairs.')
    grid = pair.a.depth.numpy()
    if from_top:
        start, stop = np.searchsorted(grid, grid[0] + metres), len(grid)
    else:
        start, stop = 0, np.searchsorted(grid, grid[-1] - metres, side='right')
    if stop - start < 2:
        raise ValueError(f'Pair {pair.pair_id}: cropped reference requires at least two points.')
    depth = pair.a.depth[start:stop]
    relative = ((depth - depth[0]) / 100.).to(pair.a.features.dtype).unsqueeze(1)
    raw = torch.cat((pair.a.features[start:stop, :FEATURE_COUNT - 1], relative), dim=1)
    a = restore_well_views(WellInput(raw, depth), pair.a.features.shape[1])
    truth = pair.target.depth.numpy().copy()
    outside = (truth < float(depth[0]) - label_tolerance) | (truth > float(depth[-1]) + label_tolerance)
    truth[outside] = -1.
    return Pair(pair.pair_id, a, pair.b, make_targets(depth.numpy(), truth))


def resample_recorded_logs(source, positions):
    """Interpolate only between adjacent, observed samples in the source log."""
    depth = source.depth.numpy()
    raw = source.features.numpy()
    observed = raw[:, len(CURVES):2 * len(CURVES)].astype(bool)
    right = np.searchsorted(depth, positions).clip(0, len(depth) - 1)
    left = (right - 1).clip(0)
    exact = depth[right] == positions
    inside = (positions >= depth[0]) & (positions <= depth[-1])
    valid = inside[:, None] & np.where(exact[:, None], observed[right], observed[left] & observed[right])
    weight = np.zeros_like(positions, dtype=np.float64)
    np.divide(positions - depth[left], depth[right] - depth[left], out=weight, where=~exact & (left != right))
    interpolated = raw[left, :len(CURVES)] + (raw[right, :len(CURVES)] - raw[left, :len(CURVES)]) * weight[:, None]
    readings = np.where(exact[:, None], raw[right, :len(CURVES)], interpolated)
    return np.where(valid, readings, 0.).astype(np.float32), valid


def example_grid(depth, span_fraction, rng):
    first, last = np.rint(depth[[0, -1]] * 10_000).astype(np.int64)
    span = int((last - first) * rng.uniform(*span_fraction))
    start = int(rng.integers(first, last - span + 1))
    step = int(rng.choice(SYNTHETIC_STEP_TICKS))
    return np.arange(start, start + span + 1, step, dtype=np.int64) / 10_000.


def synthetic_well(source, positions, displayed_depth, scale, rng):
    values, observed = resample_recorded_logs(source, positions)
    gr_index, res_index, ress_index = METER_CURVES
    values[observed[:, gr_index], gr_index] += rng.uniform(-.35, .35)
    log_offset = rng.uniform(-.15, .15)
    for i in (res_index, ress_index):
        values[observed[:, i], i] += log_offset / scale[i]
    depth = torch.from_numpy(displayed_depth.copy())
    relative = (displayed_depth - displayed_depth[0]) / 100.
    features = torch.from_numpy(np.column_stack((values, observed, relative)).astype(np.float32))
    return restore_well_views(WellInput(features, depth), source.features.shape[1])


def synthetic_training_pair(pair, scale, rng):
    """Use two windows of a training A well with a known physical correspondence."""
    source = pair.a
    depth = source.depth.numpy()
    a_positions = example_grid(depth, (.72, .90), rng)
    b_positions = example_grid(depth, (.50, .70), rng)
    a = synthetic_well(source, a_positions, a_positions, scale, rng)
    b_offset = int(rng.integers(-400, 401))
    b = synthetic_well(source, b_positions, b_positions + b_offset, scale, rng)
    overlap = (b_positions >= a_positions[0]) & (b_positions <= a_positions[-1])
    label = np.where(overlap, b_positions, -1.)
    return Pair(pair.pair_id, a, b, make_targets(a_positions, label))


def collate(pairs):
    a = pad_sequence([p.a.features for p in pairs], batch_first=True)
    b = pad_sequence([p.b.features for p in pairs], batch_first=True)
    a_length = torch.tensor([len(p.a.depth) for p in pairs])
    b_length = torch.tensor([len(p.b.depth) for p in pairs])
    batch = {'a': a, 'b': b, 'a_depth': pad_sequence([p.a.depth for p in pairs], batch_first=True),
             'b_depth': pad_sequence([p.b.depth for p in pairs], batch_first=True),
             'a_pad': torch.arange(a.shape[1])[None, :] >= a_length[:, None],
             'b_pad': torch.arange(b.shape[1])[None, :] >= b_length[:, None]}
    if pairs[0].target is not None:
        for field in ('depth', 'left', 'right', 'right_weight'):
            batch[field] = pad_sequence([getattr(p.target, field) for p in pairs], batch_first=True)
    return batch


class M1(nn.Module):
    """Shared self-attention stacks and one score per A depth or no match."""

    def __init__(self, dropout=.1):
        super().__init__()
        width = 48
        self.input_projection = nn.Linear(FEATURE_COUNT, width)
        self.encoder = nn.ModuleList([
            nn.TransformerEncoderLayer(width, 4, dim_feedforward=96, dropout=dropout, batch_first=True)
            for _ in range(2)
        ])
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.no_match = nn.Linear(width, 1)
        self.score_scale = width ** -.5

    def encode(self, x, padding, depth=None):
        x = self.input_tokens(x, padding)
        for layer in self.encoder:
            x = layer(x, src_key_padding_mask=padding)
        return x

    def input_tokens(self, x, padding):
        return self.project_input(x)

    def project_input(self, x):
        return self.input_projection(x)

    def forward(self, a, b, a_pad, b_pad, a_depth=None, b_depth=None):
        a_encoded = self.encode(a, a_pad, a_depth)
        b_encoded = self.encode(b, b_pad, b_depth)
        return self.score(a_encoded, self.condition_b(b_encoded, a_encoded, a_pad), a_pad, b_pad)

    def condition_b(self, b_encoded, a_encoded, a_pad):
        return b_encoded

    def score(self, a_encoded, b_encoded, a_pad, b_pad):
        candidates = (self.query(b_encoded) @ self.key(a_encoded).transpose(1, 2)) * self.score_scale
        candidates = self.refine_scores(candidates, a_pad, b_pad)
        candidates = candidates.masked_fill(a_pad[:, None, :], -torch.inf)
        return torch.cat((candidates, self.no_match(b_encoded)), dim=-1)

    def refine_scores(self, candidates, a_pad, b_pad):
        return candidates


class M2(M1):
    """M1 with one cross-attention block before the candidate scores."""

    def __init__(self, dropout=.1):
        super().__init__(dropout=dropout)
        width = self.input_projection.out_features
        self.cross_attention = nn.MultiheadAttention(width, 4, dropout=dropout, batch_first=True)
        self.cross_norm = nn.LayerNorm(width)
        self.cross_ff = nn.Sequential(nn.Linear(width, 96), nn.ReLU(), nn.Dropout(dropout), nn.Linear(96, width))
        self.cross_ff_norm = nn.LayerNorm(width)
        self.cross_dropout = nn.Dropout(dropout)

    def condition_b(self, b_encoded, a_encoded, a_pad):
        context, _ = self.cross_attention(b_encoded, a_encoded, a_encoded, key_padding_mask=a_pad, need_weights=False)
        b_encoded = self.cross_norm(b_encoded + self.cross_dropout(context))
        return self.cross_ff_norm(b_encoded + self.cross_dropout(self.cross_ff(b_encoded)))


def residual_well_convolution(x, padding, convolution, norm):
    pad = padding.unsqueeze(-1)
    x = x.masked_fill(pad, 0.)
    local = convolution(x.transpose(1, 2)).transpose(1, 2)
    return norm(x + F.gelu(local)).masked_fill(pad, 0.)


class M1Conv(M1):
    """M1 with a shared residual seven-sample convolution before self-attention."""

    def __init__(self, dropout=.1):
        super().__init__(dropout=dropout)
        width = self.input_projection.out_features
        self.local_conv = nn.Conv1d(width, width, kernel_size=7, padding=3)
        self.local_norm = nn.LayerNorm(width)

    def input_tokens(self, x, padding):
        # Linear bias would otherwise give the padding a nonzero embedding.
        return residual_well_convolution(super().input_tokens(x, padding), padding, self.local_conv, self.local_norm)


class M1ConvScoreMap(M1Conv):
    """Refine candidate scores with neighbouring A and B depth candidates."""

    def __init__(self, dropout=.1):
        super().__init__(dropout=dropout)
        self.near_scores = nn.Conv2d(1, 8, kernel_size=7, padding=3)
        self.wide_scores = nn.Conv2d(1, 8, kernel_size=7, dilation=3, padding=9)
        self.score_mix = nn.Conv2d(16, 1, kernel_size=1)
        nn.init.zeros_(self.score_mix.weight)
        nn.init.zeros_(self.score_mix.bias)

    def refine_scores(self, candidates, a_pad, b_pad):
        padded = b_pad[:, :, None] | a_pad[:, None, :]
        valid_scores = candidates.masked_fill(padded, 0.)
        grid = valid_scores.unsqueeze(1)
        context = torch.cat((F.gelu(self.near_scores(grid)), F.gelu(self.wide_scores(grid))), dim=1)
        residual = self.score_mix(context).squeeze(1)
        return (valid_scores + residual).masked_fill(padded, 0.)


class M1ConvMeter(M1Conv):
    """M1Conv plus 1 m and 4 m directional slopes from the three core logs."""

    uses_meter_features = True

    def __init__(self, dropout=.1):
        super().__init__(dropout=dropout)
        self.slope_projection = nn.Linear(2 * SLOPE_COUNT, self.input_projection.out_features, bias=False)
        nn.init.zeros_(self.slope_projection.weight)

    def project_input(self, x):
        split = FEATURE_COUNT - 1
        original = torch.cat((x[..., :split], self.start_depth_feature(x)), dim=-1)
        return super().project_input(original) + self.slope_projection(x[..., split:-1])

    def start_depth_feature(self, x):
        return x[..., -1:]


class M1ConvMeterNoStart(M1ConvMeter):
    """Ablate the distance-from-start input while keeping the same weights and logs."""

    def start_depth_feature(self, x):
        return torch.zeros_like(x[..., -1:])


class M1ConvMeterWellView(M1ConvMeter):
    """Add an independently projected within-well view of the core curves."""

    uses_well_view = True

    def __init__(self, dropout=.1):
        super().__init__(dropout=dropout)
        self.well_projection = nn.Linear(WELL_VIEW_FEATURE_COUNT, self.input_projection.out_features, bias=False)
        nn.init.zeros_(self.well_projection.weight)

    def project_input(self, x):
        split = METER_FEATURE_COUNT - 1
        original = torch.cat((x[..., :split], x[..., -1:]), dim=-1)
        return super().project_input(original) + self.well_projection(x[..., split:-1])


class M1ConvMeterRelative(M1ConvMeterNoStart):
    """Use signed metre differences within each well as a learned attention bias."""

    def __init__(self, dropout=.1):
        super().__init__(dropout=dropout)
        self.register_buffer('distance_boundaries', torch.tensor([5_000, 10_000, 20_000, 40_000, 80_000, 160_000, 320_000]),
                             persistent=False)
        self.mid_bucket = self.distance_boundaries.numel() + 1
        self.relative_bias = nn.ModuleList([nn.Embedding(2 * self.mid_bucket + 1, layer.self_attn.num_heads)
                                            for layer in self.encoder])
        for table in self.relative_bias:
            nn.init.zeros_(table.weight)

    def distance_buckets(self, depth):
        # Preserve the LAS grid's four decimal places at exact bucket boundaries.
        ticks = (depth * 10_000).round().long()
        difference = ticks[:, None, :] - ticks[:, :, None]
        magnitude = torch.bucketize(difference.abs(), self.distance_boundaries) + 1
        return self.mid_bucket + difference.sign().long() * magnitude

    def encode(self, x, padding, depth=None):
        if depth is None:
            raise ValueError('Relative attention requires measured LAS depths.')
        x = self.input_tokens(x, padding)
        buckets = self.distance_buckets(depth)
        for layer, table in zip(self.encoder, self.relative_bias):
            bias = table(buckets).permute(0, 3, 1, 2).to(x.dtype)
            bias = bias.masked_fill(padding[:, None, None, :], -torch.inf).flatten(0, 1)
            # Call attention directly so the fused encoder cannot treat finite biases as a boolean mask.
            attention, _ = layer.self_attn(x, x, x, attn_mask=bias, need_weights=False)
            x = layer.norm1(x + layer.dropout1(attention))
            feedforward = layer.linear2(layer.dropout(layer.activation(layer.linear1(x))))
            x = layer.norm2(x + layer.dropout2(feedforward))
        return x


class BidirectionalWellBlock(nn.Module):
    """Self-attention in each well, followed by simultaneous cross-attention."""

    def __init__(self, width, dropout):
        super().__init__()
        self.within = nn.MultiheadAttention(width, 4, dropout=dropout, batch_first=True)
        self.across = nn.MultiheadAttention(width, 4, dropout=dropout, batch_first=True)
        self.within_norm = nn.LayerNorm(width)
        self.across_norm = nn.LayerNorm(width)
        self.output_norm = nn.LayerNorm(width)
        self.feedforward = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Dropout(dropout),
                                         nn.Linear(2 * width, width))
        self.dropout = nn.Dropout(dropout)

    def forward(self, a, b, a_pad, b_pad, a_position=None, b_position=None):
        a_query = a if a_position is None else a + a_position
        b_query = b if b_position is None else b + b_position
        a_self = self.within(a_query, a_query, a, key_padding_mask=a_pad, need_weights=False)[0]
        b_self = self.within(b_query, b_query, b, key_padding_mask=b_pad, need_weights=False)[0]
        a = self.within_norm(a + self.dropout(a_self))
        b = self.within_norm(b + self.dropout(b_self))
        a_context = self.across(a, b, b, key_padding_mask=b_pad, need_weights=False)[0]
        b_context = self.across(b, a, a, key_padding_mask=a_pad, need_weights=False)[0]
        a = self.across_norm(a + self.dropout(a_context))
        b = self.across_norm(b + self.dropout(b_context))
        a = self.output_norm(a + self.dropout(self.feedforward(a)))
        b = self.output_norm(b + self.dropout(self.feedforward(b)))
        return a.masked_fill(a_pad.unsqueeze(-1), 0.), b.masked_fill(b_pad.unsqueeze(-1), 0.)


class CoarseFineWells(nn.Module):
    """Learn a distribution over metre regions and score original A depths."""

    uses_meter_features = True

    def __init__(self, dropout=.1):
        super().__init__()
        width = 32
        self.input_projection = nn.Linear(FEATURE_COUNT + 2 * SLOPE_COUNT, width)
        self.local_conv = nn.Conv1d(width, width, kernel_size=7, padding=3)
        self.local_norm = nn.LayerNorm(width)
        self.coarse = nn.ModuleList([BidirectionalWellBlock(width, dropout) for _ in range(2)])
        self.fuse = nn.Linear(2 * width, width)
        self.fine = BidirectionalWellBlock(width, dropout)
        self.region_query = nn.Linear(width, width)
        self.region_key = nn.Linear(width, width)
        self.depth_query = nn.Linear(width, width)
        self.depth_key = nn.Linear(width, width)
        self.no_match = nn.Linear(width, 1)
        self.score_scale = width ** -.5

    def input_tokens(self, x, padding):
        return residual_well_convolution(self.input_projection(x), padding, self.local_conv, self.local_norm)

    @staticmethod
    def pool_regions(tokens, depth, padding):
        # Use the LAS precision so exact 4 m boundaries do not drift with the origin.
        ticks = (depth * 10_000).round().long()
        regions = ((ticks - ticks[:, :1]) // int(REGION_WIDTH_M * 10_000)).masked_fill(padding, 0)
        membership = F.one_hot(regions).to(tokens.dtype).masked_fill(padding.unsqueeze(-1), 0.)
        count = membership.sum(dim=1)
        pooled = (membership.transpose(1, 2) @ tokens) / count.clamp_min(1.).unsqueeze(-1)
        return pooled, count.eq(0), regions

    def add_region_context(self, fine, coarse, region, padding):
        gathered = coarse.gather(1, region.unsqueeze(-1).expand_as(fine))
        x = fine + self.fuse(torch.cat((fine, gathered), dim=-1))
        return x.masked_fill(padding.unsqueeze(-1), 0.)

    def score_with_regions(self, a, b, a_pad, b_pad, a_depth, b_depth):
        a, b = self.input_tokens(a, a_pad), self.input_tokens(b, b_pad)
        a_regions, ac_pad, a_index = self.pool_regions(a, a_depth, a_pad)
        b_regions, bc_pad, b_index = self.pool_regions(b, b_depth, b_pad)
        for block in self.coarse:
            a_regions, b_regions = block(a_regions, b_regions, ac_pad, bc_pad)
        a = self.add_region_context(a, a_regions, a_index, a_pad)
        b = self.add_region_context(b, b_regions, b_index, b_pad)
        a, b = self.fine(a, b, a_pad, b_pad)

        coarse_score = (self.region_query(b) @ self.region_key(a_regions).transpose(1, 2)) * self.score_scale
        region_log_prob = F.log_softmax(coarse_score.masked_fill(ac_pad[:, None, :], -torch.inf), dim=-1)
        # A uniform region distribution should leave the scores unchanged.
        relative_support = region_log_prob + (~ac_pad).sum(1).log()[:, None, None]
        depth_score = (self.depth_query(b) @ self.depth_key(a).transpose(1, 2)) * self.score_scale
        support = relative_support.gather(-1, a_index[:, None, :].expand_as(depth_score))
        scores = (depth_score + support).masked_fill(a_pad[:, None, :], -torch.inf)
        return torch.cat((scores, self.no_match(b)), dim=-1), region_log_prob

    def forward(self, a, b, a_pad, b_pad, a_depth=None, b_depth=None):
        if a_depth is None or b_depth is None:
            raise ValueError('The coarse-to-fine model requires measured depths from both wells.')
        return self.score_with_regions(a, b, a_pad, b_pad, a_depth, b_depth)[0]


MODEL_CLASSES = {'m1': M1, 'm2': M2, 'm1_conv': M1Conv, 'm1_conv_scoremap': M1ConvScoreMap,
                 'm1_conv_meter': M1ConvMeter, 'm1_conv_meter_nostart': M1ConvMeterNoStart,
                 'm1_conv_meter_relative': M1ConvMeterRelative, 'coarse_fine': CoarseFineWells,
                 'm1_conv_meter_well_view': M1ConvMeterWellView}
PARAMETER_COUNTS = {M1: 43_441, M2: 62_401, M1Conv: 59_713, M1ConvScoreMap: 60_530,
                    M1ConvMeter: 60_865, M1ConvMeterNoStart: 60_865, M1ConvMeterRelative: 61_001,
                    CoarseFineWells: 53_377, M1ConvMeterWellView: 61_153}


def depth_loss_terms(logits, batch, metric_loss=False):
    valid = ~batch['b_pad']
    log_prob = F.log_softmax(logits[valid], dim=-1)
    none_index = logits.size(-1) - 1
    left = batch['left'][valid].masked_fill(batch['left'][valid] == -1, none_index)
    right = batch['right'][valid].masked_fill(batch['right'][valid] == -1, none_index)
    weight = batch['right_weight'][valid]
    left_prob = log_prob.gather(1, left[:, None]).squeeze(1)
    right_prob = log_prob.gather(1, right[:, None]).squeeze(1)
    ce = -torch.lerp(left_prob, right_prob, weight).mean()
    if not metric_loss:
        return ce, None

    actual = batch['depth'][valid]
    candidate_depth = batch['a_depth'][valid.nonzero(as_tuple=True)[0]]
    match = actual.ne(-1)
    # A padded A candidate already has zero probability after the masked softmax.
    depth_cost = (candidate_depth - actual[:, None]).abs().clamp(max=5.)
    depth_cost = torch.where(match[:, None], depth_cost, 5.).to(log_prob.dtype)
    probabilities = log_prob.exp()
    expected_m = ((probabilities[:, :-1] * depth_cost).sum(dim=1) + 5. * probabilities[:, -1] * match).mean()
    return ce, expected_m


def soft_depth_loss(logits, batch):
    return depth_loss_terms(logits, batch)[0]


def depth_neighbourhood_credit(depth, dtype):
    distances = (depth[:, :, None] - depth[:, None, :]).abs()
    return (1 - distances / 5.).clamp_min(0.).to(dtype)


def hard_negative_loss(logits, batch):
    """Rank the labelled neighbourhood above high-scoring, nonoverlapping alternatives."""
    actual = batch['depth']
    matched = ~batch['b_pad'] & actual.ne(-1.)
    if not matched.any():
        return logits[..., -1].sum() * 0.

    # Condition on an existing match so the ranking loss does not train the no-match logit.
    depth = batch['a_depth']
    probabilities = logits[..., :-1].softmax(dim=-1)
    support = (probabilities @ depth_neighbourhood_credit(depth, probabilities.dtype))[matched]
    pair_index = matched.nonzero(as_tuple=True)[0]
    candidates = depth[pair_index]
    offset = (candidates - actual[matched, None]).abs()
    positive_credit = (1 - offset / 5.).clamp_min(0.).to(probabilities.dtype)
    positive = (probabilities[matched] * positive_credit).sum(dim=-1, keepdim=True)

    with torch.no_grad():
        remaining = support.detach().masked_fill(batch['a_pad'][pair_index] | (offset < HARD_NEGATIVE_MIN_DISTANCE), -torch.inf)
        indices, selected = [], []
        for _ in range(HARD_NEGATIVE_COUNT):
            value, index = remaining.max(dim=-1, keepdim=True)
            indices.append(index)
            selected.append(torch.isfinite(value))
            centre = candidates.gather(-1, index)
            remaining = remaining.masked_fill((candidates - centre).abs() < HARD_NEGATIVE_MIN_DISTANCE, -torch.inf)
        indices = torch.cat(indices, dim=-1)
        selected = torch.cat(selected, dim=-1)

    negatives = support.gather(-1, indices)
    margin = np.log(1.5)
    loss = F.softplus(negatives.clamp_min(1e-8).log() - positive.clamp_min(1e-8).log() + margin)
    return loss.masked_fill(~selected, 0.).sum() / selected.sum().clamp_min(1)


def only_common_curves(x):
    x = x.clone()
    x[..., OPTIONAL + [i + len(CURVES) for i in OPTIONAL]] = 0
    return x


def decode(logits, a_depth):
    candidate = logits.argmax(dim=-1)
    no_match = candidate == a_depth.shape[1]
    predicted = a_depth.gather(1, candidate.clamp_max(a_depth.shape[1] - 1))
    return predicted.masked_fill(no_match, -1.)


def expected_depth_choice(logits, a_depth, a_pad):
    """Choose an A depth by its expected score improvement over no match."""
    prob = logits.softmax(dim=-1)
    # Depths farther than 5 m provide no advantage over the capped penalty.
    credit = depth_neighbourhood_credit(a_depth, prob.dtype)
    depth_value = (prob[..., :-1] @ credit).masked_fill(a_pad[:, None, :], -torch.inf)
    value, candidate = depth_value.max(dim=-1)
    depth = a_depth.gather(1, candidate)
    return depth, value - prob[..., -1]


def decode_expected(logits, a_depth, a_pad):
    depth, advantage = expected_depth_choice(logits, a_depth, a_pad)
    return depth.masked_fill(advantage <= 0, -1.)


def score_rows(predicted, actual):
    predicted_match, actual_match = predicted.ne(-1), actual.ne(-1)
    both = predicted_match & actual_match
    wrong_depth = torch.where(both, (predicted - actual).abs().clamp(max=5.), 0.)
    missed = ~predicted_match & actual_match
    false = predicted_match & ~actual_match
    return wrong_depth, missed, false


def forward(model, batch, stress=False):
    a, b = batch['a'], batch['b']
    if stress:
        a, b = only_common_curves(a), only_common_curves(b)
    return model(a, b, batch['a_pad'], batch['b_pad'], batch.get('a_depth'), batch.get('b_depth'))


@torch.no_grad()
def check_conv_padding(model, batch):
    for side in ('a', 'b'):
        features, padding = batch[side], batch[f'{side}_pad']
        assert padding.any()
        ordinary = model.input_tokens(features, padding)
        changed = model.input_tokens(features.masked_fill(padding.unsqueeze(-1), 100.), padding)
        torch.testing.assert_close(ordinary, changed, atol=0, rtol=0)
        assert torch.count_nonzero(ordinary[padding]) == 0
        index = int(padding.sum(dim=1).argmax())
        length = int((~padding[index]).sum())
        single = model.input_tokens(features[index:index + 1, :length], padding[index:index + 1, :length])
        # A different batch shape can select a different GPU kernel in float32.
        torch.testing.assert_close(single[0], ordinary[index, :length], atol=5e-5, rtol=1e-5)


@torch.no_grad()
def check_score_map_padding(model, batch):
    a_pad, b_pad = batch['a_pad'], batch['b_pad']
    padded = b_pad[:, :, None] | a_pad[:, None, :]
    assert padded.any()
    scores = torch.randn(padded.shape, device=padded.device)
    original_weight = model.score_mix.weight.detach().clone()
    try:
        # Test with a nonzero correction, even though the block starts as an identity.
        model.score_mix.weight.fill_(.05)
        actual = model.refine_scores(scores, a_pad, b_pad)
        altered = model.refine_scores(scores.masked_fill(padded, float('inf')), a_pad, b_pad)
        torch.testing.assert_close(actual, altered, atol=0, rtol=0)
        assert torch.count_nonzero(actual[padded]) == 0
        assert torch.isfinite(actual).all() and (actual - scores)[~padded].abs().max() > 0
    finally:
        model.score_mix.weight.copy_(original_weight)


def check(prepared, model):
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    name = type(model).__name__
    expected_params = PARAMETER_COUNTS[type(model)]
    if n_params != expected_params or n_params > 100_000:
        raise ValueError(f'{name} has {n_params:,} parameters, expected {expected_params:,} within the 100,000 limit')
    print(f'{name} trainable parameters: {n_params:,}')
    print(prepared.summary.to_string(index=False))
    print('Validation pair IDs:', ', '.join(str(p.pair_id) for p in prepared.validation))
    print(pd.DataFrame({'curve': CURVES, 'center': prepared.center, 'scale': prepared.scale}).round(6).to_string(index=False))
    print('Unexpected invalid reading count:', len(prepared.anomalies))
    for key, curve, row, depth, raw in prepared.anomalies[:20]:
        print(f'  {key} {curve}, LAS row {row}, depth {depth:g}, raw value {raw:g}')
    empty = [p for p in prepared.evaluation if (~p.b.features[:, 7:14].bool().any(dim=1)).any()]
    empty_rows = sum(int((~p.b.features[:, 7:14].bool().any(dim=1)).sum()) for p in empty)
    print(f'Evaluation: {len(prepared.evaluation)} pairs; {empty_rows} real B rows with no log readings')
    assert empty_rows == 26, 'The known empty B rows must remain in the evaluation input'

    toy = make_targets(np.array([10., 10.5]), np.array([10.2, -1.]))
    toy_batch = {'b_pad': torch.tensor([[False, False, True]]),
                 'left': F.pad(toy.left[None, :], (0, 1)), 'right': F.pad(toy.right[None, :], (0, 1)),
                 'right_weight': F.pad(toy.right_weight[None, :], (0, 1)),
                 'depth': F.pad(toy.depth[None, :], (0, 1)), 'a_depth': torch.tensor([[10., 10.5]])}
    toy_logits = torch.tensor([[[.6, .3, .1], [.1, .3, .6], [.1, .1, .8]]]).log()
    expected = -(0.6 * np.log(.6) + 0.4 * np.log(.3) + np.log(.6)) / 2
    assert np.isclose(float(soft_depth_loss(toy_logits, toy_batch)), expected)
    ce, expected_m = depth_loss_terms(toy_logits, toy_batch, metric_loss=True)
    assert np.isclose(float(ce), expected) and np.isclose(float(expected_m), (0.71 + 2.) / 2)
    toy_batch['a_depth'] = F.pad(toy_batch['a_depth'], (0, 1))
    padded_logits = torch.cat((toy_logits[..., :-1], torch.full((1, 3, 1), -torch.inf), toy_logits[..., -1:]), dim=-1)
    padded_ce, padded_expected = depth_loss_terms(padded_logits, toy_batch, metric_loss=True)
    torch.testing.assert_close(ce, padded_ce)
    torch.testing.assert_close(expected_m, padded_expected)
    components = score_rows(torch.tensor([20., -1., 10., -1., 10.5]), torch.tensor([10., 10., -1., -1., 10.]))
    assert [float(c.sum()) for c in components] == [5.5, 1., 1.]
    candidate_depth = torch.tensor([[10., 10.5, 11., 30., 0.]])
    candidate_pad = torch.tensor([[False, False, False, False, True]])
    candidate_logits = torch.tensor([[[.21, .19, .20, .14, 0., .26], [.11, .10, .07, .12, 0., .60]]]).log()
    assert decode(candidate_logits, candidate_depth).tolist() == [[-1., -1.]]
    assert decode_expected(candidate_logits, candidate_depth, candidate_pad).tolist() == [[10.5, -1.]]

    first = next(p for p in prepared.train if p.target.depth.eq(-1).any())
    second = next(p for p in prepared.train if len(p.a.depth) != len(first.a.depth) and len(p.b.depth) != len(first.b.depth))
    examples = (first, second)
    batch = collate(examples)
    if isinstance(model, M1Conv):
        check_conv_padding(model, batch)
        print('Convolution padding check passed for both wells, including real boundary rows.')
    if isinstance(model, M1ConvScoreMap):
        check_score_map_padding(model, batch)
        print('Score-map padding check passed for both A columns and B rows.')
    logits = forward(model, batch)
    assert torch.isfinite(logits[..., -1]).all()
    actual_candidates = ~batch['a_pad'][:, None, :].expand_as(logits[..., :-1])
    assert torch.isfinite(logits[..., :-1][actual_candidates]).all()
    assert torch.isneginf(logits[..., :-1][~actual_candidates]).all()
    loss = soft_depth_loss(logits, batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    model.zero_grad(set_to_none=True)

    model.eval()
    with torch.no_grad():
        test_batch = collate(empty)
        out = forward(model, test_batch)
        depth = decode(out, test_batch['a_depth'])
        real = ~test_batch['b_pad']
        assert torch.isfinite(depth[real]).all() and int(real.sum()) == sum(len(p.b.depth) for p in empty)
        stressed = only_common_curves(test_batch['b'])
        assert torch.equal(stressed[..., -1], test_batch['b'][..., -1])
        assert torch.count_nonzero(stressed[..., OPTIONAL + [i + len(CURVES) for i in OPTIONAL]]) == 0
    print('Forward, backward, padding and empty-row prediction checks passed. No weights were updated by these checks.')


@torch.no_grad()
def validate(model, loader, device, stress=False, expected=False):
    model.eval()
    total_loss = total_depth = 0.
    n = missed = false = 0
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        logits = forward(model, batch, stress=stress)
        valid = ~batch['b_pad']
        count = int(valid.sum())
        total_loss += float(soft_depth_loss(logits, batch)) * count
        if expected:
            pred = decode_expected(logits, batch['a_depth'], batch['a_pad'])[valid]
        else:
            pred = decode(logits, batch['a_depth'])[valid]
        wrong_depth, missed_rows, false_rows = score_rows(pred, batch['depth'][valid])
        total_depth += float(wrong_depth.sum())
        missed += int(missed_rows.sum())
        false += int(false_rows.sum())
        n += count
    return {'loss': total_loss / n, 'score_m': (total_depth + 5 * (missed + false)) / n,
            'depth_component_m': total_depth / n, 'missed_matches': missed, 'false_matches': false, 'rows': n}


def select_device(name):
    if name == 'auto':
        name = 'cuda' if torch.cuda.is_available() else 'cpu'
    if name == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested, but this PyTorch environment cannot access it.')
    return torch.device(name)


def configure_reproducibility(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def compare_checkpoint(prepared, args):
    device = select_device(args.device)
    model = MODEL_CLASSES[args.model]().to(device)
    model.load_state_dict(torch.load(args.compare_checkpoint, weights_only=True, map_location='cpu'))
    loader = DataLoader(prepared.validation, batch_size=args.batch_size, collate_fn=collate)
    records = []
    for stress, data in [(False, 'original'), (True, 'GR/RES/RESS only')]:
        for expected, rule in [(False, 'argmax'), (True, 'expected capped error')]:
            result = validate(model, loader, device, stress=stress, expected=expected)
            records.append(dict(validation=data, decoder=rule, **result))
    print(pd.DataFrame(records).round(6).to_string(index=False))

    margins, errors = [], []
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        real_match = ~batch['b_pad'] & batch['depth'].ne(-1)
        logits = forward(model, batch)
        depth, margin = expected_depth_choice(logits, batch['a_depth'], batch['a_pad'])
        margins.append(margin[real_match].cpu())
        errors.append((depth[real_match] - batch['depth'][real_match]).abs().cpu())
    margin, error = torch.cat(margins), torch.cat(errors)
    print(f'True matches: {int((margin > 0).sum())}/{len(error)} pass the expected-cost gate. '
          f'Median relative score advantage: {float(margin.median()):.4f}.')
    print(f'Location diagnostic ignoring rejection on true-match rows: {(error < 5).float().mean():.1%} within 5 m, '
          f'median absolute error {float(error.median()):.2f} m.')


def train_model(prepared, args):
    """Train the agreed single model and save the best validation state_dict."""
    if args.weights.exists():
        raise FileExistsError(f'Choose an unused checkpoint path: {args.weights}')
    history_path = args.weights.with_suffix('.csv')
    if history_path.exists():
        raise FileExistsError(f'Choose an unused history path: {history_path}')
    device = select_device(args.device)
    hardware = torch.cuda.get_device_name() if device.type == 'cuda' else 'CPU'
    configure_reproducibility(args.seed)
    model = MODEL_CLASSES[args.model](dropout=args.dropout).to(device)
    generator = torch.Generator().manual_seed(args.seed)
    crop_rng = np.random.default_rng(args.seed)
    optional_rng = np.random.default_rng(np.random.SeedSequence([args.seed, 1]))
    synthetic_rng = np.random.default_rng(np.random.SeedSequence([args.seed, 2]))
    augmentation = dict.fromkeys(('cropped', 'new_no_match', 'optional_dropped', 'synthetic',
                                  'synthetic_no_match', 'synthetic_positive_offset', 'synthetic_different_step'), 0)

    def collate_training(pairs):
        augmented = []
        for pair in pairs:
            use_synthetic = args.synthetic_pairs and synthetic_rng.random() < SYNTHETIC_PAIR_PROBABILITY
            if use_synthetic:
                pair = synthetic_training_pair(pair, prepared.scale, synthetic_rng)
            if args.crop_a and crop_rng.random() < A_CROP_PROBABILITY:
                changed = crop_reference(pair, from_top=bool(crop_rng.integers(2)), metres=crop_rng.uniform(*A_CROP_RANGE_M),
                                         label_tolerance=0. if use_synthetic else LABEL_TOLERANCE_M)
                augmentation['cropped'] += 1
                augmentation['new_no_match'] += int((pair.target.depth.ne(-1) & changed.target.depth.eq(-1)).sum())
                pair = changed
            if use_synthetic:
                augmentation['synthetic'] += 1
                truth = pair.target.depth.numpy()
                match = truth != -1.
                shift = truth[match] - float(pair.a.depth[0]) - (pair.b.depth.numpy()[match] - float(pair.b.depth[0]))
                augmentation['synthetic_no_match'] += int((~match).sum())
                augmentation['synthetic_positive_offset'] += int(shift.size > 0 and np.median(shift) > 5.)
                a_step = float(pair.a.depth[1] - pair.a.depth[0])
                b_step = float(pair.b.depth[1] - pair.b.depth[0])
                augmentation['synthetic_different_step'] += int(abs(a_step - b_step) > .001)
            augmented.append(pair)
        batch = collate(augmented)
        if args.drop_optional:
            dropped = torch.from_numpy(optional_rng.random(len(augmented)) < OPTIONAL_DROP_PROBABILITY)
            augmentation['optional_dropped'] += int(dropped.sum())
            for side in ('a', 'b'):
                batch[side][dropped] = only_common_curves(batch[side][dropped])
        return batch

    train_loader = DataLoader(prepared.train, batch_size=args.batch_size, shuffle=True, generator=generator,
                              collate_fn=collate_training if args.crop_a or args.drop_optional or args.synthetic_pairs else collate)
    val_loader = DataLoader(prepared.validation, batch_size=args.batch_size, collate_fn=collate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    history = []
    started = time.perf_counter()
    best_score, best_epoch, updates = float('inf'), 0, 0
    epochs = args.fixed_epochs or args.epochs
    selection_rule = 'expected capped error' if args.fixed_epochs else 'argmax'
    stop_rule = 'fixed length' if args.fixed_epochs else f'patience={args.patience}'
    objective = 'soft CE + expected capped metres / 5' if args.metric_loss else 'soft CE'
    if args.hard_negative_loss:
        objective = f'soft CE + {HARD_NEGATIVE_WEIGHT:g} * hard-negative region ranking'
    print(f'Training {args.model.upper()} on {hardware}: seed={args.seed}, batch={args.batch_size}, lr={args.learning_rate}, '
          f'weight_decay={args.weight_decay}, dropout={args.dropout}, epochs={epochs}, {stop_rule}, '
          f'checkpoint decoder={selection_rule}, objective={objective}')
    if args.crop_a:
        print(f'A crop: probability={A_CROP_PROBABILITY}, metres={A_CROP_RANGE_M}; one end only')
    if args.drop_optional:
        print(f'Optional-curve dropout: {OPTIONAL_DROP_PROBABILITY:.0%} of training pairs, both wells')
    if args.synthetic_pairs:
        print(f'Synthetic pairs: {SYNTHETIC_PAIR_PROBABILITY:.0%} of training slots, two windows from a training A well')
    for epoch in range(1, epochs + 1):
        model.train()
        augmentation = dict.fromkeys(augmentation, 0)
        loss_sum, ce_sum, expected_sum, ranking_sum, matched_rows, rows = 0., 0., 0., 0., 0, 0
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            logits = forward(model, batch)
            ce, expected_m = depth_loss_terms(logits, batch, metric_loss=args.metric_loss)
            loss = ce if expected_m is None else ce + expected_m / 5.
            if args.hard_negative_loss:
                ranking = hard_negative_loss(logits, batch)
                loss = loss + HARD_NEGATIVE_WEIGHT * ranking
                count_matched = int((~batch['b_pad'] & batch['depth'].ne(-1.)).sum())
                ranking_sum += float(ranking.detach()) * count_matched
                matched_rows += count_matched
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Non-finite training loss at epoch {epoch}, update {updates + 1}')
            loss.backward()
            optimizer.step()
            updates += 1
            count = int((~batch['b_pad']).sum())
            loss_sum += float(loss.detach()) * count
            ce_sum += float(ce.detach()) * count
            if expected_m is not None:
                expected_sum += float(expected_m.detach()) * count
            rows += count
        metrics = validate(model, val_loader, device)
        selected = metrics
        record = dict(epoch=epoch, updates=updates, train_loss=loss_sum / rows, train_ce=ce_sum / rows,
                      train_expected_m=expected_sum / rows if args.metric_loss else None,
                      train_region_ranking=ranking_sum / max(1, matched_rows) if args.hard_negative_loss else None,
                      hard_negative_weight=HARD_NEGATIVE_WEIGHT if args.hard_negative_loss else 0.,
                      hard_negative_min_distance=HARD_NEGATIVE_MIN_DISTANCE if args.hard_negative_loss else None,
                      hard_negative_count=HARD_NEGATIVE_COUNT if args.hard_negative_loss else None,
                      training_objective=objective, elapsed_s=time.perf_counter() - started,
                      **{f'val_{key}': value for key, value in metrics.items()}, hardware=hardware,
                      seed=args.seed, split_seed=SPLIT_SEED, batch_size=args.batch_size,
                      learning_rate=args.learning_rate, weight_decay=args.weight_decay, dropout=args.dropout,
                      checkpoint_decoder=selection_rule, model=args.model,
                      cudnn_deterministic=torch.backends.cudnn.deterministic,
                      cudnn_benchmark=torch.backends.cudnn.benchmark,
                      a_crop_probability=A_CROP_PROBABILITY if args.crop_a else 0.,
                      a_crop_min_m=A_CROP_RANGE_M[0] if args.crop_a else None,
                      a_crop_max_m=A_CROP_RANGE_M[1] if args.crop_a else None,
                      cropped_training_pairs=augmentation['cropped'],
                      crop_new_no_match_rows=augmentation['new_no_match'],
                      optional_drop_probability=OPTIONAL_DROP_PROBABILITY if args.drop_optional else 0.,
                      optional_dropped_training_pairs=augmentation['optional_dropped'],
                      synthetic_pair_probability=SYNTHETIC_PAIR_PROBABILITY if args.synthetic_pairs else 0.,
                      synthetic_training_pairs=augmentation['synthetic'],
                      synthetic_no_match_rows=augmentation['synthetic_no_match'],
                      synthetic_positive_offset_pairs=augmentation['synthetic_positive_offset'],
                      synthetic_different_step_pairs=augmentation['synthetic_different_step'])
        if args.fixed_epochs:
            selected = validate(model, val_loader, device, expected=True)
            record.update({f'val_expected_{key}': value for key, value in selected.items()})
        history.append(record)
        comparison = f" | expected {selected['score_m']:.4f} m" if args.fixed_epochs else ''
        print(f"Epoch {epoch:02d} | updates {updates:4d} | train loss {record['train_loss']:.4f} | "
              f"train CE {record['train_ce']:.4f} | val CE {metrics['loss']:.4f} | "
              f"argmax {metrics['score_m']:.4f} m{comparison}", flush=True)
        if selected['score_m'] < best_score:
            best_score, best_epoch = selected['score_m'], epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if not args.fixed_epochs and epoch - best_epoch >= args.patience:
            break
    model.load_state_dict(best_state)
    original = validate(model, val_loader, device, expected=bool(args.fixed_epochs))
    stress = validate(model, val_loader, device, stress=True, expected=bool(args.fixed_epochs))
    args.weights.parent.mkdir(parents=True, exist_ok=True)
    with args.weights.open('xb') as file:
        torch.save(best_state, file)
    with history_path.open('x', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    print(f'Best epoch {best_epoch}, {updates} total updates, {time.perf_counter() - started:.1f} seconds')
    print(f'Original validation ({selection_rule}):', original)
    print(f'GR/RES/RESS-only validation ({selection_rule}):', stress)
    if args.fixed_epochs:
        print('Original validation on the same weights (argmax):', validate(model, val_loader, device))
    n_matches = sum(int(pair.target.depth.ne(-1).sum()) for pair in prepared.validation)
    print(f"Always-no-match reference on the same validation pairs: {5 * n_matches / original['rows']:.4f} m")
    print('Weights:', args.weights)
    print('Learning history:', history_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--zip', type=Path, default=Path.home() / 'Downloads' / 'math482-well-correlation-2026.zip')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--epochs', type=int, choices=(0, 3, 20), default=0)
    mode.add_argument('--fixed-epochs', type=int, choices=(20, 40), default=0,
                      help='Train all epochs and record both score rules at every epoch.')
    mode.add_argument('--compare-checkpoint', type=Path, help='Compare two decoders on saved weights without training.')
    parser.add_argument('--model', choices=tuple(MODEL_CLASSES), default='m1')
    loss_options = parser.add_mutually_exclusive_group()
    loss_options.add_argument('--metric-loss', action='store_true', help='Add expected capped metres / 5 to soft cross-entropy.')
    loss_options.add_argument('--hard-negative-loss', action='store_true', help='Rank labelled regions against three high-scoring alternatives.')
    parser.add_argument('--crop-a', action='store_true', help='Randomly trim one end of A during training and rebuild labels.')
    parser.add_argument('--drop-optional', action='store_true', help='Keep only GR, RES and RESS in half the training pairs.')
    parser.add_argument('--synthetic-pairs', action='store_true', help='Mix in labelled windows from training A wells.')
    parser.add_argument('--seed', type=int, default=482)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--learning-rate', type=float, default=.0003)
    parser.add_argument('--weight-decay', type=float, default=.01)
    parser.add_argument('--dropout', type=float, default=.1)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--weights', type=Path)
    args = parser.parse_args()
    if args.weights is None:
        args.weights = Path(__file__).with_name(f'well_log_{args.model.upper()}_weights.pt')
    if min(args.batch_size, args.patience) < 1 or args.learning_rate <= 0 or args.weight_decay < 0 or not 0 <= args.dropout < 1:
        parser.error('Use a positive batch size, patience and learning rate, a nonnegative weight decay and dropout in [0, 1).')
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    configure_reproducibility(args.seed)
    print(f'PyTorch {torch.__version__}')
    print(f'cuDNN deterministic={torch.backends.cudnn.deterministic}, benchmark={torch.backends.cudnn.benchmark}')
    prepared = prepare(args.zip)
    if getattr(MODEL_CLASSES[args.model], 'uses_meter_features', False):
        add_meter_features(prepared)
    if getattr(MODEL_CLASSES[args.model], 'uses_well_view', False):
        add_well_views(prepared)
    check(prepared, MODEL_CLASSES[args.model](dropout=args.dropout))
    if args.compare_checkpoint:
        compare_checkpoint(prepared, args)
    if args.epochs or args.fixed_epochs:
        train_model(prepared, args)


if __name__ == '__main__':
    main()
