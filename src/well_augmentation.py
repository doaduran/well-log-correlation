"""Training-only geometry and measurement perturbations for labelled well pairs."""

from dataclasses import dataclass

import numpy as np
import torch

from baseline import (
    CURVES, METER_CURVES, Pair, WellInput, append_meter_features, make_targets, resample_recorded_logs,
)


AUGMENT_PROBABILITY = .5
LOCAL_WARP_PROBABILITY = .25
LOCAL_WARP_WINDOW_M = 16.
MAX_LOCAL_STRAIN = .08
LEVEL_SHIFT_PROBABILITY = .25


@dataclass(frozen=True)
class MeasurementShift:
    gr_api: float
    resistivity_log10: float


def fit_measurement_shift(training_pairs, scale):
    """Fit symmetric offsets from matched, measured A/B training rows."""
    gr, res, ress = METER_CURVES
    resistivity = [res, ress]
    gr_difference, resistivity_difference = [], []
    for pair in training_pairs:
        target = pair.target.depth.numpy()
        matched = target != -1.
        a, a_observed = resample_recorded_logs(pair.a, target[matched])
        b = pair.b.features.numpy()[matched]
        difference = (b[:, :len(CURVES)] - a) * scale
        shared = a_observed & b[:, len(CURVES):2 * len(CURVES)].astype(bool)
        if shared[:, gr].sum() >= 20:
            gr_difference.append(np.median(difference[shared[:, gr], gr]))
        measured = shared[:, resistivity].all(axis=1)
        if measured.sum() >= 20:
            common_difference = difference[measured][:, resistivity].mean(axis=1)
            resistivity_difference.append(np.median(common_difference))

    def mild_radius(differences, cap):
        if not differences:
            raise ValueError('Measurement shifts require shared, labelled training readings.')
        low, center, high = np.quantile(differences, [.25, .5, .75])
        return min(cap, .5 * max(center - low, high - center))

    return MeasurementShift(mild_radius(gr_difference, .75 * scale[gr]),
                            mild_radius(resistivity_difference, .30))


def shift_measurement_levels(pair, limits, scale, rng):
    """Shift one well's GR and common log-resistivity level without moving samples."""
    gr, res, ress = METER_CURVES
    shift_a = rng.integers(2) == 0
    source = pair.a if shift_a else pair.b
    features = source.features.clone()
    gr_delta = rng.uniform(-limits.gr_api, limits.gr_api)
    resistivity_delta = rng.uniform(-limits.resistivity_log10, limits.resistivity_log10)
    # Constant offsets cancel out in the existing fixed-metre differences.
    for curve, offset in ((gr, gr_delta), (res, resistivity_delta), (ress, resistivity_delta)):
        observed = features[:, curve + len(CURVES)].bool()
        features[observed, curve] += offset / scale[curve]
    changed = WellInput(features, source.depth, source.mud_type)
    return Pair(pair.pair_id, changed if shift_a else pair.a, pair.b if shift_a else changed, pair.target)


def fit_local_depth_warp(training_pairs):
    """Estimate mild local strain from labelled, uninterrupted training intervals."""
    pair_spreads = []
    for pair in training_pairs:
        depth = pair.b.depth.numpy()
        truth = pair.target.depth.numpy()
        right = np.searchsorted(depth, depth + LOCAL_WARP_WINDOW_M)
        left = np.flatnonzero(right < len(depth))
        right = right[left]
        missing = np.r_[0, np.cumsum(truth == -1.)]
        delta_a = truth[right] - truth[left]
        valid = (missing[right + 1] == missing[left]) & (delta_a > 0.)
        if valid.sum() < 10:
            continue
        log_ratio = np.log(delta_a[valid] / (depth[right[valid]] - depth[left[valid]]))
        pair_spreads.append(np.quantile(abs(log_ratio - np.median(log_ratio)), .75))
    if not pair_spreads:
        raise ValueError('Local warping requires labelled training intervals.')
    return min(MAX_LOCAL_STRAIN, float(np.expm1(np.median(pair_spreads))) / 2.)


def warp_reference_depth(pair, strain_limit, rng):
    """Move A samples and labelled depths together, preserving the recorded rows."""
    depth = pair.a.depth.numpy()
    span = depth[-1] - depth[0]
    if span < LOCAL_WARP_WINDOW_M or strain_limit == 0.:
        return pair
    n_intervals = max(2, round(span / LOCAL_WARP_WINDOW_M))
    knots = np.linspace(depth[0], depth[-1], n_intervals + 1)
    # Center the interval strains to keep both endpoints fixed.
    strain = rng.uniform(-strain_limit, strain_limit, n_intervals)
    strain -= np.average(strain, weights=np.diff(knots))
    strain *= strain_limit / max(strain_limit, np.max(abs(strain)))
    displacement = np.r_[0., np.cumsum(strain * np.diff(knots))]
    displacement[-1] = 0.
    adjusted = depth + np.interp(depth, knots, displacement)

    relative = torch.from_numpy(((adjusted - adjusted[0]) / 100.).astype(np.float32))
    raw = torch.column_stack((pair.a.features[:, :2 * len(CURVES)], relative))
    reference = WellInput(raw, torch.from_numpy(adjusted), pair.a.mud_type)
    reference.features = append_meter_features(reference)

    truth = pair.target.depth.numpy().copy()
    known = truth != -1.
    truth[known] += np.interp(truth[known], knots, displacement)
    return Pair(pair.pair_id, reference, pair.b, make_targets(adjusted, truth))


@dataclass
class PerturbationRanges:
    gr_offset: tuple
    gr_log_gain: tuple
    resistivity_log_offset: tuple
    warp_limit: float


def fit_perturbations(training_pairs, scale):
    """Measure real A/B differences at labelled correspondences in the fitting split."""
    gr, gr_gain, res, stretch = [], [], [], []
    gr_idx, res_idx, ress_idx = METER_CURVES
    for pair in training_pairs:
        target = pair.target.depth.numpy()
        matched = target != -1.
        reference, observed = resample_recorded_logs(pair.a, target[matched])
        b = pair.b.features.numpy()[matched]
        shared = observed & b[:, len(CURVES):2 * len(CURVES)].astype(bool)
        for curve in METER_CURVES:
            valid = shared[:, curve]
            if valid.sum() < 20:
                continue
            a_values, b_values = reference[valid, curve], b[valid, curve]
            delta = float(np.median(b_values - a_values))
            if curve == gr_idx:
                gr.append(delta)
                a_iqr, b_iqr = [np.subtract(*np.quantile(x, [.75, .25])) for x in (a_values, b_values)]
                if min(a_iqr, b_iqr) > .1:
                    gr_gain.append(np.log(b_iqr / a_iqr))
            elif curve in (res_idx, ress_idx):
                res.append(delta * scale[curve])

        b_depth = pair.b.depth.numpy()
        left = np.arange(len(b_depth))
        right = np.searchsorted(b_depth, b_depth + 4.)
        inside = right < len(b_depth)
        left, right = left[inside], right[inside]
        missing = np.r_[0, np.cumsum(~matched)]
        contiguous = missing[right + 1] == missing[left]
        delta_a = target[right[contiguous]] - target[left[contiguous]]
        delta_b = b_depth[right[contiguous]] - b_depth[left[contiguous]]
        if (delta_a > 0).any():
            stretch.append(float(np.median(delta_a[delta_a > 0] / delta_b[delta_a > 0])))

    def centered_range(values, max_change):
        lo, mid, hi = np.quantile(values, [.25, .5, .75])
        radius = min(float(max(mid - lo, hi - mid)) * .5, max_change)
        return -radius, radius

    lo, hi = np.quantile(stretch, [.25, .75])
    warp_limit = min(.12, .5 * max(abs(lo - 1.), abs(hi - 1.)))
    return PerturbationRanges(centered_range(gr, .75), centered_range(gr_gain, .30), centered_range(res, .30), float(warp_limit))


def crop_slice(depth, from_top, metres):
    if from_top:
        return slice(np.searchsorted(depth, depth[0] + metres), None)
    return slice(None, np.searchsorted(depth, depth[-1] - metres, side='right'))


def make_well(values, observed, depth):
    relative = (depth - depth[0]) / 100.
    features = torch.from_numpy(np.column_stack((values, observed, relative)).astype(np.float32))
    result = WellInput(features, torch.from_numpy(depth.copy()))
    result.features = append_meter_features(result)
    return result


def perturb_pair(pair, ranges, scale, rng, extreme=False):
    """Keep both geological logs and transform A depths and B's labels consistently."""
    a_depth = pair.a.depth.numpy()
    b_depth = pair.b.depth.numpy()
    a_slice = crop_slice(a_depth, bool(rng.integers(2)), 2. if extreme else rng.uniform(2., 8.))
    b_slice = crop_slice(b_depth, bool(rng.integers(2)), 0. if extreme else rng.uniform(0., 6.))
    a_source = a_depth[a_slice]
    start, end = a_source[0], a_source[-1]
    wavelength = end - start
    phase = rng.uniform(0., 2 * np.pi)
    global_scale = ranges.warp_limit if extreme else rng.uniform(-ranges.warp_limit, ranges.warp_limit)
    bend = 0. if extreme else rng.uniform(-ranges.warp_limit, ranges.warp_limit) * .5

    def warp(depth):
        x = depth - start
        angular = 2 * np.pi / wavelength
        return start + x * (1. + global_scale) + bend * (np.sin(angular * x + phase) - np.sin(phase)) / angular

    warped_depth = warp(a_source)
    step = int(round(np.median(np.diff(a_source)) * 10_000))
    first_tick = int(round(start * 10_000))
    last_tick = int(np.floor(warped_depth[-1] * 10_000 + 1e-8))
    grid_depth = np.arange(first_tick, last_tick + 1, step, dtype=np.int64) / 10_000.
    a_warped = WellInput(pair.a.features[a_slice], torch.from_numpy(warped_depth))
    a_values, a_observed = resample_recorded_logs(a_warped, grid_depth)
    b_features = pair.b.features[b_slice].numpy()
    b_values = b_features[:, :len(CURVES)].copy()
    b_observed = b_features[:, len(CURVES):2 * len(CURVES)].astype(bool)

    gr, res, ress = METER_CURVES
    values, observed = (a_values, a_observed) if rng.integers(2) == 0 else (b_values, b_observed)
    if observed[:, gr].any():
        measured = values[observed[:, gr], gr]
        center = np.median(measured)
        values[observed[:, gr], gr] = (measured - center) * np.exp(rng.uniform(*ranges.gr_log_gain)) + center + rng.uniform(*ranges.gr_offset)
    resistivity_shift = rng.uniform(*ranges.resistivity_log_offset)
    for curve in (res, ress):
        values[observed[:, curve], curve] += resistivity_shift / scale[curve]

    truth = pair.target.depth.numpy()[b_slice].copy()
    known = truth != -1.
    inside_crop = known & (truth >= start) & (truth <= end)
    truth[~inside_crop] = -1.
    truth[inside_crop] = warp(truth[inside_crop])
    inside_grid = (truth >= grid_depth[0]) & (truth <= grid_depth[-1])
    truth[~inside_grid] = -1.
    return Pair(pair.pair_id, make_well(a_values, a_observed, grid_depth),
                make_well(b_values, b_observed, b_depth[b_slice]), make_targets(grid_depth, truth))
