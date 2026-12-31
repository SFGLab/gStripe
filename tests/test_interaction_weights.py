"""Interaction scores affect continuity only, including after reconstruction."""
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from gstripe.evidence import refilter
from gstripe.gstripe import GraphStripeCaller
from gstripe.scoring import cumulative_stripe_scores

BEDPE = dict(input_zero_based=True, input_half_open=True)


@pytest.fixture
def loops(tmp_path):
    p = tmp_path / 'loops.bedpe'
    p.write_text('#chr1 start1 end1 chr2 start2 end2 count strength\n'
                 'chr1 0 5000 chr1 80000 85000 2 .3\n'
                 'chr1 0 5000 chr1 120000 125000 6 .5\n'
                 'chr1 80000 85000 chr1 0 5000 2 .1\n'
                 'chr1 0 5000 chr2 30000 35000 100 1\n')
    return p


@pytest.mark.parametrize('mode,col,expected', [
    ('unit', None, [1., 1., 1.]), (None, 7, [.3, .5, .1]), ('direct', 7, [.3, .5, .1]),
    ('quantile', 6, [.5, 1., .5]), ('quantile', 7, [2/3, 1., 1/3]),
])
def test_row_to_cluster_weights(loops, tmp_path, mode, col, expected):
    c = GraphStripeCaller(**BEDPE, weight_mode=mode, weight_col=col)
    s, = c.candidate_pipeline(loops, evidence_dir=tmp_path)
    f = s.features
    rows = pd.read_table(tmp_path / 'interactions.tsv')
    assert rows.petcount.tolist() == [2, 6, 2]
    np.testing.assert_allclose(rows.interaction_weight, expected)
    means = [(expected[0]+expected[2])/2, expected[1]]
    np.testing.assert_allclose(f['interaction_weight'], means)
    assert f['weight'].tolist() == [4., 6.]
    assert f['loop_count'].tolist() == [2, 1]
    assert f['stripe_score'][-1] == pytest.approx(np.sqrt(np.average(f['gap_score']**2, weights=means)))
    base, = GraphStripeCaller(**BEDPE).candidate_pipeline(loops)
    for name in ['gap_score', 'cross_score', 'raw_gap_score', 'weight', 'loop_count']:
        np.testing.assert_array_equal(f[name], base.features[name])
    assert s.aggregate_cross_score == base.aggregate_cross_score
    assert refilter(tmp_path/'candidates.tsv').stripe_id.tolist() == [x.id for x in c.select_output([s])]
    meta = json.loads((tmp_path/'run.json').read_text())
    assert meta['interaction_weighting']['mode'] == (mode or 'direct')
    assert meta['interaction_weighting']['column'] == col


@pytest.mark.parametrize('first', [0., .5, 1., 2.])
@pytest.mark.parametrize('p', [1., 2.])
def test_prefix_score_and_first_cluster_factor(first, p):
    q = np.array([.25, .75, .5])
    w = np.array([.5, 1., .25])
    got = cumulative_stripe_scores(q, p, first, w)
    expected = [q[0]] + [np.average(q[:k]**p, weights=[.5*first, 1., .25][:k])**(1/p)
                         for k in (2, 3)]
    np.testing.assert_allclose(got, expected)
    np.testing.assert_array_equal(w, [.5, 1., .25])
    np.testing.assert_array_equal(cumulative_stripe_scores(q, p, first, np.full(3, .3)),
                                  cumulative_stripe_scores(q, p, first))


def test_quantiles_before_splitting_chromosomes_and_merging_rows(tmp_path):
    p = tmp_path/'scores'
    p.write_text('chr1 0 5000 chr1 50000 55000 -2\n'
                 'chr1 0 5000 chr1 100000 105000 0\n'
                 'chr2 0 5000 chr2 40000 45000 4.5\n'
                 'chr2 0 5000 chr2 90000 95000 4.5\n')
    c = GraphStripeCaller(**BEDPE, weight_mode='quantile', weight_col=6)
    df = c._read_contacts(p)
    np.testing.assert_allclose(df.interaction_weight, [1/3.5, 2/3.5, 1, 1])
    assert (df.petcount == 1).all()
    df = df.iloc[:, :6].copy()
    df['custom'] = np.full(4, 17)
    assert (c._read_contacts(df).interaction_weight == 1).all()
    assert 'interaction_weight' not in df


def test_reconstructed_clusters_use_their_own_rows(tmp_path):
    # A new leading contact splits an old cluster. The first edge also has two rows.
    p = tmp_path / 'merge.bedpe'
    pairs = [(0, 95), (20, 80)] + [(a, b) for a in (0, 20) for b in (110, 150, 180, 210)]
    p.write_text(''.join(f'chr1 {a*1000} {a*1000+10000} chr1 {b*1000} {b*1000+5000} {i/12}\n'
                         for i, (a, b) in enumerate(pairs + [(0, 95)], 1)))
    c = GraphStripeCaller(**BEDPE, weight_col=6, first_cluster_weight=.5)
    candidates = c.candidate_pipeline(p, evidence_dir=tmp_path)
    s, = [x for x in candidates if x.direction == 'R']
    assert len(s.member_ids) == 2
    table = pd.read_table(tmp_path / 'support.tsv').merge(pd.read_table(tmp_path / 'interactions.tsv'))
    means = table.query('stripe_id == @s.id').groupby('final_order').interaction_weight.mean()
    assert len(means) == 5
    np.testing.assert_allclose(s.features['interaction_weight'], means)
    final = pd.read_table(tmp_path/'final_leaves.tsv')
    np.testing.assert_allclose(final[final.stripe_id == s.id].interaction_weight, means)
    prefix = s.trim(3)
    np.testing.assert_allclose(prefix.features['interaction_weight'], means.iloc[:3])
    np.testing.assert_allclose(prefix.features['stripe_score'], s.features['stripe_score'][:3])


@pytest.mark.parametrize('options', [
    dict(weight_col=5), dict(weight_col=6.5), dict(weight_col=True),
    dict(weight_mode='direct'), dict(weight_mode='quantile'),
    dict(weight_mode='unit', weight_col=6), dict(weight_mode='other'),
])
def test_invalid_options(options):
    with pytest.raises(ValueError, match='weight'):
        GraphStripeCaller(**options)


@pytest.mark.parametrize('bad', ['0', '-0.2', '1.1', 'NaN', 'inf', 'bad'])
def test_invalid_direct_weight(tmp_path, bad):
    p = tmp_path/'input'
    p.write_text(f'chr1 0 5000 chr1 100000 105000 {bad}\n')
    with pytest.raises(ValueError):
        GraphStripeCaller(**BEDPE, weight_col=6).full_pipeline(p)


def test_missing_column_or_empty_input(loops, tmp_path):
    with pytest.raises(ValueError, match='weight_col'):
        GraphStripeCaller(**BEDPE, weight_col=8).full_pipeline(loops)
    loops.write_text('')
    assert GraphStripeCaller(**BEDPE, weight_col=6, weight_mode='quantile').full_pipeline(
        loops, evidence_dir=tmp_path) == []


@pytest.mark.parametrize('args', [['--weight-col', '7'], ['--weight_mode', 'quantile', '--weight_col', '6']])
def test_weighted_cli(loops, tmp_path, args):
    subprocess.run([sys.executable, '-m', 'gstripe.gstripe', str(loops), str(tmp_path),
                    '--input-zero-based', '--input-half-open', '--quiet', *args], check=True)
    mode = 'direct' if args[-1] == '7' else 'quantile'
    c = GraphStripeCaller(**BEDPE, weight_col=int(args[-1]), weight_mode=mode)
    c.save_stripes(c.candidate_pipeline(loops), tmp_path/'expected.tsv')
    assert (tmp_path/'expected.tsv').read_bytes() == (tmp_path/'loops.bedpe.gstripes_raw.tsv').read_bytes()
