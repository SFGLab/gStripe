"""Half-open stripe comparisons. No plotting or Hi-C dependencies."""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class RegionsComparison:
    pairs: pd.DataFrame
    counts: pd.DataFrame
    unmatched_A: pd.DataFrame
    unmatched_B: pd.DataFrame


def _keys(keys):
    return [keys] if isinstance(keys, str) else list(keys or ())


def _intervals(frame, coords):
    from pyranges1 import PyRanges

    return PyRanges(frame.rename(columns={
        'chromosome': 'Chromosome', coords[0]: 'Start', coords[1]: 'End'
    }))


def _groups(frame, on, by, inner, coords, ids, domains):
    keys = on + by
    fields = keys + inner + list(coords)
    if not domains:
        fields.append(ids)
    if len(set(fields)) != len(fields):
        raise ValueError('Grouping, ID and coordinate columns must be distinct')
    df = frame.reset_index([k for k in fields if k not in frame.columns])[fields]
    if df.isna().any().any():
        raise ValueError('Missing comparison keys or coordinates')
    if len(df) and (not all(pd.api.types.is_integer_dtype(df[c]) for c in coords)
                    or (df[coords[0]] >= df[coords[1]]).any()):
        raise ValueError('Expected nonempty integer intervals')
    if domains:
        if len(df):
            matches = [c for c in keys + inner if c != 'chromosome']
            df = pd.DataFrame(_intervals(df, coords).merge_overlaps(
                use_strand=False, match_by=matches or None
            )).rename(columns={'Chromosome': 'chromosome', 'Start': coords[0], 'End': coords[1]})
            df = df.sort_values(fields)
        df[ids] = np.arange(len(df))
    if not keys:
        return {(): df.reset_index(drop=True)}
    return {key: block.reset_index(drop=True)
            for key, block in df.groupby(keys, observed=True, sort=False)}


def _pairs(a, b, inner, coords, tolerance):
    if a.empty or b.empty:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    def ranges(df):
        return _intervals(df[inner + list(coords)].assign(row_id=np.arange(len(df))), coords)

    hits = ranges(a).join_overlaps(
        ranges(b), strand_behavior='ignore', slack=tolerance, suffix='_B',
        match_by=[k for k in inner if k != 'chromosome'] or None
    )
    return hits['row_id'].to_numpy(dtype=int), hits['row_id_B'].to_numpy(dtype=int)


def compare_stripe_sets(
    stripes_A, stripes_B=None, by_A=None, by_B=None, on_A=None, on_B=None,
    inner_on=('chromosome', 'direction'), ids='stripe_id', tolerance=0,
    coord_cols=('anchor_start', 'anchor_end'), *, domains=False
):
    """Compare every pair of by-groups within shared on-groups.

    Return all matching rows and count distinct IDs per group, including
    zero-match groups. A gap strictly smaller than tolerance is accepted.
    Omit direction from inner_on to pool directions explicitly.
    """
    if tolerance < 0 or not isinstance(tolerance, (int, np.integer)):
        raise ValueError('Tolerance must be a nonnegative integer')
    inner = _keys(inner_on)
    on_a, on_b = _keys(on_A), _keys(on_A if on_B is None else on_B)
    by_a, by_b = _keys(by_A), _keys(by_A if by_B is None else by_B)
    if 'chromosome' not in inner or len(on_a) != len(on_b):
        raise ValueError('Require chromosome matching and equal numbers of on keys')
    if stripes_B is None:
        stripes_B = stripes_A
    groups_a = _groups(stripes_A, on_a, by_a, inner, coord_cols, ids, domains)
    groups_b = _groups(stripes_B, on_b, by_b, inner, coord_cols, ids, domains)
    keys_a = [k + '_A' for k in on_a + by_a]
    keys_b = [k + '_B' for k in on_b + by_b]
    keys = keys_a + keys_b
    fields = inner + list(coord_cols) + [ids]
    empty = pd.DataFrame(columns=fields)
    pairs, counts, unmatched_a, unmatched_b = [], [], [], []

    def compare(ka, kb):
        a = groups_a.get(ka, empty)
        b = groups_b.get(kb, empty)
        labels = dict.fromkeys(keys)
        labels.update(zip(keys_a, ka or ()))
        labels.update(zip(keys_b, kb or ()))
        ia, ib = _pairs(a, b, inner, coord_cols, tolerance)
        left = a.iloc[ia][fields].reset_index(drop=True)
        right = b.iloc[ib][fields].reset_index(drop=True)
        pair = pd.concat([left.add_suffix('_A'), right.add_suffix('_B')], axis=1)
        start, end = coord_cols
        pair['overlap'] = (np.minimum(left[end], right[end])
                           - np.maximum(left[start], right[start])).clip(lower=0)
        pairs.append(pair.assign(**labels))
        totals = dict(labels)
        for side, frame, hits, unmatched in (
            ('A', a, left, unmatched_a), ('B', b, right, unmatched_b)
        ):
            n, m = frame[ids].nunique(), hits[ids].nunique()
            totals['n_' + side] = n
            totals['m_' + side] = m
            totals['p_' + side] = m / n if n else np.nan
            missing = frame.loc[~frame[ids].isin(hits[ids]), fields]
            unmatched.append(missing.assign(**labels))
        counts.append(totals)

    shared = len(on_a)
    compared_b = set()
    for ka in groups_a:
        other = [kb for kb in groups_b if ka[:shared] == kb[:shared]]
        for kb in other or [None]:
            compare(ka, kb)
            compared_b.add(kb)
    for kb in groups_b.keys() - compared_b:
        compare(None, kb)
    if not counts:
        compare(None, None)
    def combine(chunks):
        return pd.concat(chunks, ignore_index=True)
    return RegionsComparison(combine(pairs), pd.DataFrame(counts),
                             combine(unmatched_a), combine(unmatched_b))


def compare_striping_domain_sets(stripes_A, stripes_B=None, **kwargs):
    """Union overlapping bodies per group and direction, then compare domain IDs."""
    kwargs.setdefault('coord_cols', ('start', 'end'))
    return compare_stripe_sets(stripes_A, stripes_B, domains=True, **kwargs)
