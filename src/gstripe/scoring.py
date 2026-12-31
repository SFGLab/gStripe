"""Empirical normalization and cumulative stripe continuity scores."""
from dataclasses import asdict, dataclass
import json
import math
from numbers import Real
from pathlib import Path

import numpy as np


CROSS_LOCAL_METHODS = ('asymmetric', 'mean', 'max', 'min')
CROSS_AGGREGATIONS = ('mean_of_ratios', 'ratio_of_means')
CROSS_FLOOR = 0.01
WEIGHT_MODES = ('unit', 'direct', 'quantile')


def validate_score(name, value, *, unit_interval=False):
    """Validate a nonnegative scoring parameter, including NumPy scalars."""
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
        raise ValueError(f'{name} must be finite and nonnegative')
    if unit_interval and value > 1:
        raise ValueError(f'{name} must be in [0, 1]')


def validate_cutoffs(min_stripe_score, min_cross_score):
    # A finite threshold above the attainable range deliberately selects no calls.
    validate_score('min_stripe_score', min_stripe_score)
    validate_score('min_cross_score', min_cross_score)


def local_continuity(current, following, method, *, orthogonal=False):
    """Combine neighboring gap scores, either scalars or aligned arrays."""
    if method == 'asymmetric':
        method = 'min' if orthogonal else 'max'
    if method == 'mean':
        return (current + following) / 2
    if method == 'max':
        return np.maximum(current, following)
    if method == 'min':
        return np.minimum(current, following)
    raise ValueError(f'Invalid cross_local_method: {method}')


def aggregate_cross_score(features, method):
    """Apply the denominator floor at the level where division takes place."""
    if method == 'mean_of_ratios':
        return features['cross_score'].mean()
    if method == 'ratio_of_means':
        return features['l_score'].mean() / max(features['w_score'].mean(), CROSS_FLOOR)
    raise ValueError(f'Invalid cross_aggregation: {method}')


def interaction_weights(values, mode):
    """Convert cis interaction scores to positive weights before graph aggregation."""
    if not np.isfinite(values).all():
        raise ValueError('weight_col must contain finite values')
    if mode == 'direct':
        if ((values <= 0) | (values > 1)).any():
            raise ValueError('Direct weights must be in (0, 1]. Use quantile for counts.')
        return values
    if mode == 'quantile':
        ranks = values.rank(method='average')
        return ranks / ranks.max() if len(ranks) else ranks
    raise ValueError(f'Unknown column weight mode: {mode}')


def cumulative_stripe_scores(q, exponent, first_weight, interaction_weight=None):
    """Power means along the last axis. A one-cluster prefix always reports q1."""
    terms = q ** exponent
    if interaction_weight is not None:
        # A constant multiplier cancels. Preserve the unweighted result exactly.
        w = np.asarray(interaction_weight, dtype=float)
        if not np.all((w > 0) & (w <= 1)):
            raise ValueError('Cluster interaction weights must be in (0, 1]')
        if not np.all(w == w[..., :1]):
            w = w.copy()
            w[..., 0] *= first_weight
            denom = np.cumsum(w, axis=-1)
            # The first prefix always reports q1, including when its weight is zero.
            denom[..., 0] = 1.
            scores = (np.cumsum(terms * w, axis=-1) / denom) ** (1 / exponent)
            scores[..., 0] = q[..., 0]
            return scores
    if first_weight == 1:
        means = np.cumsum(terms, axis=-1) / np.arange(1, q.shape[-1] + 1)
    else:
        terms[..., 0] *= first_weight
        weights = np.arange(q.shape[-1]) + float(first_weight)
        if first_weight == 0:
            # The first prefix has no positive weight. Keep q1 as a diagnostic only.
            weights[0] = 1
        means = np.cumsum(terms, axis=-1) / weights
    scores = means ** (1 / exponent)
    if first_weight == 0:
        scores[..., 0] = q[..., 0]
    return scores


@dataclass(frozen=True)
class GapSettings:
    """Parameters that determine the raw population and its gap measurements."""
    gap_floor_bp: int
    data_bin_size: int
    max_fan_cluster_gap: int
    max_loop_cluster_gap: int
    max_fan_cluster_span: int


@dataclass(frozen=True)
class GapReference:
    """Sorted distinct scores and counts strictly below each score, plus the total."""
    settings: GapSettings
    values: np.ndarray
    cumulative: np.ndarray

    def __post_init__(self):
        if (self.values.ndim != 1 or not self.values.size or not np.isfinite(self.values).all()
                or self.values[0] < 0 or not np.all(np.diff(self.values) > 0)
                or self.cumulative.shape != (self.values.size + 1,)
                or self.cumulative.dtype.kind != 'i' or self.cumulative[0] != 0
                or not np.all(self.cumulative[1:] > self.cumulative[:-1])):
            raise ValueError('Invalid gap reference values or observation counts')
        self.values.setflags(write=False)
        self.cumulative.setflags(write=False)

    @property
    def size(self):
        return int(self.cumulative[-1])

    @classmethod
    def fit(cls, scores, settings):
        values, counts = np.unique(scores, return_counts=True)
        return cls(settings, values, np.r_[0, counts.cumsum(dtype=np.int64)])

    def percentile(self, scores):
        """P(X < score) + 0.5 P(X = score), also for previously unseen scores."""
        lower = self.cumulative[self.values.searchsorted(scores, side='left')]
        upper = self.cumulative[self.values.searchsorted(scores, side='right')]
        return (lower.astype(float) + upper) / (2 * self.size)

    def save(self, path):
        payload = dict(format='gstripe-gap-midrank-v1', settings=asdict(self.settings),
                       values=self.values.tolist(), cumulative=self.cumulative.tolist())
        try:
            Path(path).write_text(json.dumps(payload, allow_nan=False) + '\n', encoding='utf-8')
        except OSError as exc:
            raise ValueError(f'Cannot save gap reference {path}: {exc}') from exc

    @classmethod
    def load(cls, path, settings):
        try:
            data = json.loads(Path(path).read_text(encoding='utf-8'))
            if not isinstance(data, dict) or data.get('format') != 'gstripe-gap-midrank-v1':
                raise ValueError('Unknown gap reference format')
            if data.get('settings') != asdict(settings):
                raise ValueError(f'Incompatible gap reference settings. Expected {settings}')
            return cls(settings, np.asarray(data['values'], dtype=float), np.asarray(data['cumulative']))
        except (KeyError, TypeError, ValueError, OSError, OverflowError) as exc:
            raise ValueError(f'Cannot load gap reference {path}: {exc}') from exc
