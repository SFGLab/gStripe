from __future__ import annotations

import dataclasses
import numpy as np
import pandas as pd

from typing import Tuple

from .utils import pandas_merge_threeway


_CHROMOSOME_DTYPE = 'str'
_GENOMIC_COORDINATE_DTYPE = 'int64'
_CANDIDATE_PETCOUNT_COLS = ('count', 'observed', 'petcount', 'PET', 'numCollapsed', 'numColapsed')

BEDPE_COORD_COLUMNS = [
    (0, 'chromosome_A', _CHROMOSOME_DTYPE),
    (1, 'start_A', _GENOMIC_COORDINATE_DTYPE),
    (2, 'end_A', _GENOMIC_COORDINATE_DTYPE),
    (3, 'chromosome_B', _CHROMOSOME_DTYPE),
    (4, 'start_B', _GENOMIC_COORDINATE_DTYPE),
    (5, 'end_B', _GENOMIC_COORDINATE_DTYPE)
]


def _bedpe_layout(filename, sep, skiprows, comment, coord_cols):
    """Locate the first record without consuming a record after a commented header."""
    header = []
    with open(filename, encoding='utf-8-sig') as source:
        for i, line in enumerate(source):
            if i < skiprows or not line.strip():
                continue
            commented = bool(comment and line.lstrip().startswith(comment))
            text = line.lstrip().removeprefix(comment or '').strip()
            fields = text.split(sep)
            if (max(coord_cols) < len(fields)
                    and fields[coord_cols[1]].lower() in ('start1', 'start_a', 'x1', 'starta')
                    and fields[coord_cols[2]].lower() in ('end1', 'end_a', 'x2', 'enda')):
                header = fields
                continue
            if commented:
                continue
            if len(fields) < 6:
                raise ValueError(f'Expected six BEDPE fields on line {i + 1}')
            if header and len(header) != len(fields):
                raise ValueError(f'Header and record widths differ on line {i + 1}')
            return header, fields, i
    return header, [], 0


def read_raw_contacts_from_bedpe(
        filename, *extra_cols, sep=None, skiprows=-1, comment='#', min_petcount=0,
        chromosomes=None, intrachromosomal=True, interchromosomal=True,
        nrows=None, petcount_col=-1, fix_chromosome=True, coord_cols=None, weight_col=None
):
    """Read BEDPE. contact_idx is the zero-based data record before filtering.

    By default use whitespace (comma for .csv). coord_cols maps the six BEDPE
    fields in A/B order to source indices. Extra fields are (index, name, dtype).
    Support is an index, a header name, -1 for detection or None to ignore it.
    weight_col selects a raw numeric field independently of PET support.
    skiprows skips physical lines before header detection.
    """
    if sep is None and str(filename).lower().endswith('.csv'):
        sep = ','
    if sep == r'\s+':
        sep = None
    if sep is not None and len(sep) != 1:
        raise ValueError('Expected a single delimiter or whitespace')
    if coord_cols is None:
        coord_cols = range(6)
    if len(coord_cols) != 6 or min(coord_cols) < 0:
        raise ValueError('Expected six coordinate column indices')
    header, first, offset = _bedpe_layout(filename, sep, skiprows, comment, coord_cols)
    columns = [(idx, name, dtype) for idx, (_, name, dtype) in zip(coord_cols, BEDPE_COORD_COLUMNS)]
    if isinstance(petcount_col, str):
        petcount_col = header.index(petcount_col)
    inferred_seventh = False
    if petcount_col == -1:
        petcount_col = next((header.index(c) for c in _CANDIDATE_PETCOUNT_COLS if c in header), None)
        if (not header and len(first) == 7 and first[6].lstrip('+-').isdigit() and 6 not in coord_cols
                and all(i != 6 for i, _, _ in extra_cols)):
            petcount_col = 6  # ChIA-PIPE
            inferred_seventh = True
    if petcount_col is not None:
        columns.append((petcount_col, 'petcount', 'float64'))
    if weight_col is not None:
        width = len(first or header)
        if weight_col in coord_cols or weight_col < 0 or (width and weight_col >= width):
            raise ValueError('weight_col must select an existing non-coordinate column (zero-based)')
        if weight_col != petcount_col:
            columns.append((weight_col, 'weight_input', 'float64'))
    columns.extend(extra_cols)
    indices, names, _ = zip(*columns)
    if len(set(indices)) != len(columns) or len(set(names)) != len(columns):
        raise ValueError('Duplicate column index or name')
    if min(indices) < 0 or (first and max(indices) >= len(first)):
        raise ValueError('BEDPE column out of bounds')
    if not first:
        df = pd.DataFrame({name: pd.Series(dtype=dtype) for _, name, dtype in columns})
    else:
        df = pd.read_table(
            filename, header=None, sep=sep or r'\s+', skiprows=offset,
            usecols=list(indices), dtype={i: dtype for i, _, dtype in columns},
            comment=comment, nrows=nrows, na_filter=False,
            float_precision='round_trip' if weight_col is not None else None,
        ).loc[:, list(indices)]
        df.columns = names
    df.index.name = 'contact_idx'
    if weight_col is not None and weight_col == petcount_col:
        df['weight_input'] = df['petcount']
        # A headerless signed score can start with an integer and resemble a PET count.
        if inferred_seventh and (df.petcount < 0).any():
            df.drop(columns='petcount', inplace=True)
            petcount_col = None
    for side in ('A', 'B'):
        chrom = 'chromosome_' + side
        if df[chrom].eq('').any():
            raise ValueError('Missing BEDPE chromosome')
        if fix_chromosome:
            df[chrom] = df[chrom].str.replace(r'^(?!chr)', 'chr', regex=True)
        if (df['end_' + side] < df['start_' + side]).any():
            raise ValueError('BEDPE end precedes start')
    selected = pd.Series(True, index=df.index)
    if petcount_col is not None:
        if not np.isfinite(df.petcount).all() or (df.petcount < 0).any():
            raise ValueError('Support must be finite and nonnegative')
        selected &= df.petcount >= min_petcount
    if not intrachromosomal:
        selected &= df.chromosome_A != df.chromosome_B
    if not interchromosomal:
        selected &= df.chromosome_A == df.chromosome_B
    if isinstance(chromosomes, str):
        selected &= (df.chromosome_A == chromosomes) | (df.chromosome_B == chromosomes)
    elif chromosomes is not None:
        selected &= df.chromosome_A.isin(chromosomes) & df.chromosome_B.isin(chromosomes)
    return order_contacts(df.loc[selected].copy())


def order_contacts(df):
    """Put cis endpoints in genomic order, including paired annotation fields."""
    reverse = (df.chromosome_A == df.chromosome_B) & (
        (df.start_A > df.start_B) | ((df.start_A == df.start_B) & (df.end_A > df.end_B))
    )
    if reverse.any():
        for a in df.columns:
            if not a.endswith('_A'):
                continue
            b = a[:-2] + '_B'
            if b in df:
                df.loc[reverse, [a, b]] = df.loc[reverse, [b, a]].to_numpy(copy=True)
    return df


def convert_contact_coordinates(df, *, input_zero_based=False, input_half_open=False):
    """Convert both endpoints in place to nonempty zero-based half-open intervals."""
    origin = 0 if input_zero_based else 1
    for side in ('A', 'B'):
        a, b = 'start_' + side, 'end_' + side
        for col in (a, b):
            if df[col].isna().any() or (len(df) and not pd.api.types.is_integer_dtype(df[col])):
                raise ValueError(f'{col} must contain integer coordinates')
        start, end = df[a].astype('int64'), df[b].astype('int64')
        invalid = (start < origin) | (end < start)
        if input_half_open:
            invalid |= end == start
        if invalid.any():
            i = invalid.to_numpy().nonzero()[0][0]
            convention = 'half-open' if input_half_open else 'inclusive'
            raise ValueError(
                f'Invalid anchor {side} at input index {df.index[i]}: '
                f'{start.iloc[i]}, {end.iloc[i]}. Expected a nonempty {origin}-based '
                f'{convention} interval. For BEDPE use --input-zero-based --input-half-open.'
            )
        df[a] = start - origin
        df[b] = end + (int(not input_half_open) - origin)


def normalize_contacts(bedpe_df: pd.DataFrame, sort_anchors_by='start') -> Tuple[pd.DataFrame, pd.DataFrame]:
    contacts = bedpe_df.copy()
    contacts['length'] = np.abs(contacts.start_A - contacts.start_B + contacts.end_A - contacts.end_B) // 2

    anchor_id_parts = ['chromosome', 'start', 'end']
    contacts_data_cols = ['petcount', 'length']
    if 'source_row' in contacts:
        contacts_data_cols.append('source_row')
    if 'interaction_weight' in contacts:
        contacts_data_cols.append('interaction_weight')
    id_cols = [
        f'{part}_{which_anchor}'
        for which_anchor in ('A', 'B')
        for part in anchor_id_parts
    ]
    anchors = bedpe_df[id_cols]
    anchors.columns = pd.MultiIndex.from_product([
        ('A', 'B'),
        anchor_id_parts
    ])

    anchors = anchors.stack(0, future_stack=True)
    anchors = anchors.drop_duplicates(subset=anchor_id_parts, keep='first')
    anchors = anchors[anchor_id_parts]  # reorder columns
    anchors['midpoint'] = (anchors.start + anchors.end) // 2
    anchors['length'] = anchors.end - anchors.start
    anchors.sort_values(['chromosome', sort_anchors_by], inplace=True, ignore_index=True)
    anchors.index.names = ['anchor_id']

    anchor_id_a = [f'{s}_A' for s in anchor_id_parts]
    anchor_id_b = [f'{s}_B' for s in anchor_id_parts]

    contacts = pandas_merge_threeway(
        anchors.reset_index(), contacts, anchors.reset_index(),
        anchor_id_a, anchor_id_b, ['chromosome', 'start', 'end'],
        suffixes=('_A', '', '_B')
    )
    contacts = contacts[['anchor_id_A', 'anchor_id_B'] + contacts_data_cols]
    contacts.index.names = ['contact_id']

    return anchors, contacts


@dataclasses.dataclass
class Region:
    chromosome: str
    start: int
    end: int
