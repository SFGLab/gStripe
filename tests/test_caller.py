import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gstripe.evidence import refilter
from gstripe.genomic_tools import read_raw_contacts_from_bedpe as read
from gstripe.gstripe import GraphStripeCaller


BEDPE = dict(input_zero_based=True, input_half_open=True)
EXAMPLE = Path(__file__).parents[1] / 'examples/basic_test.bedpe'


def test_endpoint_order(tmp_path):
    header, *rows = EXAMPLE.read_text().splitlines()
    reverse = tmp_path / 'reverse.bedpe'
    with reverse.open('w') as f:
        print(header, file=f)
        for row in rows:
            cols = row.split()
            print(*cols[3:], *cols[:3], sep='\t', file=f)
    for path in (EXAMPLE, reverse):
        caller = GraphStripeCaller(**BEDPE)
        output = tmp_path / 'calls.tsv'
        caller.save_stripes(caller.candidate_pipeline(path), output)
        if path == EXAMPLE:
            forward = output.read_bytes()
            calls = pd.read_table(output)
            assert calls.stripe_id.tolist() == [3, 0]
            np.testing.assert_allclose(calls.stripe_score, [0.5245699296672572, 0.7597742720337696])
        else:
            assert output.read_bytes() == forward


def test_mixed_whitespace_and_header(tmp_path):
    path = tmp_path / 'loops'
    path.write_text('#chr1\tx1\tx2\tchr2\ty1\ty2\tobserved\tnumCollapsed\n'
                    '# version 1\n1 2 3\tchr1 5 6 8.0 2\n1 6 7 2 4 5 3 1\n1 5 6 1 1 2 4 3\n')
    df = read(path, interchromosomal=False)
    assert df.index.tolist() == [0,2]
    assert df.chromosome_A.tolist() == ['chr1','chr1']
    assert df.start_A.tolist() == [2,1]
    assert df.petcount.tolist() == [8,4]
    assert read(path, petcount_col='numCollapsed').petcount.tolist() == [2,1,3]
    assert read(path, nrows=1).index.tolist() == [0]


def test_mapping_support_and_strand(tmp_path):
    path = tmp_path / 'test.csv'
    path.write_text('foo,1,10,15,1,1,5,8,+,-\n')
    df = read(path, (8,'strand_A',str), (9,'strand_B',str),
              coord_cols=range(1,7), petcount_col=7)
    assert df.loc[0, ['start_A','start_B','strand_A','strand_B','petcount']].tolist() == [1,10,'-','+',8]
    path.write_text('1,1,5,1,10,15,12\n')
    assert read(path).petcount.tolist() == [12]
    with pytest.raises(ValueError):
        read(path, petcount_col=8)
    path.write_text('1,1,5,1,10,15,-1\n')
    with pytest.raises(ValueError):
        read(path, petcount_col=6)
    path.write_text('1,broken,5,1,10,15\n')
    with pytest.raises(ValueError):
        read(path)


@pytest.mark.parametrize('content', ['', 'chr1 0 5000 chr1 0 5000\n', 'chr1 0 5000 chr2 0 5000\n'])
def test_empty_or_no_edges(tmp_path, content):
    path = tmp_path / 'test.bedpe'
    path.write_text(content)
    assert GraphStripeCaller(**BEDPE).full_pipeline(path, evidence_dir=tmp_path) == []
    assert refilter(tmp_path / 'candidates.tsv').empty


def test_evidence(tmp_path):
    caller = GraphStripeCaller(**BEDPE)
    caller.full_pipeline(EXAMPLE, evidence_dir=tmp_path)
    assert json.loads((tmp_path / 'run.json').read_text())['schema_version'] == 7
    def load(stem):
        return pd.read_table(tmp_path / (stem + '.tsv'))
    leaves = load('leaves')
    support = load('support')
    interactions = load('interactions')
    assert len(interactions) == 15
    assert leaves.leaf_id.is_unique
    assert set(leaves.scoring_partner_id.dropna()) <= set(leaves.leaf_id)
    assert set(load('partners').partner_leaf_id) <= set(leaves.leaf_id)
    links = set(support[['leaf_id', 'partner_leaf_id', 'source_row']].itertuples(index=False, name=None))
    assert all((j,i,k) in links for i,j,k in links)
    assert support.groupby('source_row').size().eq(2).all()
    agg = support.merge(interactions).groupby('leaf_id').petcount.agg(['size','sum'])
    np.testing.assert_array_equal(agg['size'], leaves.loop_count)
    np.testing.assert_array_equal(agg['sum'], leaves.weight)
    first = leaves[leaves.partial_size == 1]
    np.testing.assert_allclose(first.stripe_score, first.gap_score)
    assert set(leaves.stripe_id.dropna()) == set(load('candidates').stripe_id)
    for score, cross in [(0,0), (.6,0), (0,1), (1,101)]:
        expected = GraphStripeCaller(min_stripe_score=score, min_cross_score=cross, **BEDPE).full_pipeline(EXAMPLE)
        observed = refilter(tmp_path / 'candidates.tsv', score, cross)
        assert observed.stripe_id.tolist() == [s.id for s in expected]


def test_final_cutoffs_monotone_and_inclusive(tmp_path):
    GraphStripeCaller(**BEDPE).full_pipeline(EXAMPLE, evidence_dir=tmp_path)
    path = tmp_path / 'candidates.tsv'
    all_calls = refilter(path, 0, 0)
    for row in all_calls.itertuples():
        assert row.stripe_id in set(refilter(path, row.stripe_score, row.mean_cross_score).stripe_id)
    for key in ('min_stripe_score', 'min_cross_score'):
        prev = set(all_calls.stripe_id)
        for value in (0., .5, .6, .9, 1., 100., 101.):
            cutoffs = dict(min_stripe_score=0, min_cross_score=0)
            cutoffs[key] = value
            observed = set(refilter(path, **cutoffs).stripe_id)
            assert observed <= prev
            prev = observed
        assert not prev


def test_output_cutoffs_are_inclusive_and_use_mean():
    from copy import copy
    template = GraphStripeCaller(**BEDPE).candidate_pipeline(EXAMPLE)[0]

    def stripe(score, cross):
        s = copy(template)
        s.features = {'stripe_score': np.array([0., score]), 'cross_score': np.array(cross)}
        return s

    keep = stripe(.6, [2., 1.])
    low_mean = stripe(.7, [0., 2.])
    low_terminal = stripe(.59, [2., 2.])
    calls = [keep, low_mean, low_terminal]
    selected = GraphStripeCaller().select_output(calls)
    assert len(selected) == 1 and selected[0] is keep
    assert GraphStripeCaller(min_cross_score=0).select_output(calls)[1] is low_mean
    assert GraphStripeCaller(min_stripe_score=0).select_output(calls)[1] is low_terminal


def test_default_pipeline_and_refilter(tmp_path):
    caller = GraphStripeCaller(**BEDPE)
    calls = caller.full_pipeline(EXAMPLE, evidence_dir=tmp_path)
    assert [s.id for s in calls] == [0]
    assert refilter(tmp_path / 'candidates.tsv').stripe_id.tolist() == [0]
    settings = json.loads((tmp_path / 'run.json').read_text())['caller']
    assert settings['min_stripe_score'] == .6 and settings['min_cross_score'] == 1.5


@pytest.mark.parametrize('args,ids', [
    ([], [0]),
    (['--min_stripe_score', '0', '--min_cross_score', '0'], [3, 0]),
    (['--min_cross_score', '101'], []),
    (['--min_stripe_score', '.9'], []),
])
def test_dual_output(tmp_path, args, ids):
    subprocess.run([sys.executable, '-m', 'gstripe.gstripe', str(EXAMPLE), str(tmp_path),
                    '--name', 'sample', '--quiet', '--evidence', '--input-zero-based', '--input-half-open', *args], check=True)
    raw = tmp_path / 'sample.gstripes_raw.tsv'
    filtered = tmp_path / 'sample.gstripes_filtered.tsv'
    assert raw.read_bytes() == (tmp_path / 'sample.evidence/candidates.tsv').read_bytes()
    assert pd.read_table(raw).stripe_id.tolist() == [3, 0]
    assert pd.read_table(filtered).stripe_id.tolist() == ids
    header, left, right = raw.read_bytes().splitlines(keepends=True)
    records = {3: left, 0: right}
    assert filtered.read_bytes() == header + b''.join(records[i] for i in ids)


@pytest.mark.parametrize('args,method,gap,cutoff,counts', [
    ([], 'exact', 10000, .5, {'L': 2, 'R': 2}),
    (['--max-merge-gap', '15000'], 'exact', 15000, .5, {'L': 2, 'R': 1}),
    (['--max-merge-gap', '15000', '--merge-orientation', 'strict'], 'exact', 15000, .5, {'L': 2, 'R': 2}),
    (['--max-merge-gap', '15000', '--merge-orientation', 'constituent'], 'exact', 15000, .5, {'L': 2, 'R': 1}),
    (['--max-merge-gap', '15000', '--merge-method', 'exact-v1'], 'exact-v1', 15000, .5, {'L': 2, 'R': 1}),
    (['--max_merge_gap', '15000', '--merge-similarity-cutoff', '1'], 'exact', 15000, 1, {'L': 2, 'R': 2}),
    (['--merge_method', 'legacy'], 'legacy', 10000, .5, {'L': 1, 'R': 1}),
])
def test_merge_cli_and_evidence(tmp_path, args, method, gap, cutoff, counts):
    # Identical distal sets. The gaps are 15 kb for R and 55 kb for L.
    path = tmp_path / 'shared.bedpe'
    path.write_text(''.join(f'chr1 {a} {a+5000} chr1 {b} {b+5000}\n'
                            for a in (0, 20000) for b in (80000, 140000)))
    subprocess.run([sys.executable, '-m', 'gstripe.gstripe', str(path), str(tmp_path),
                    '--name', 'shared', '--quiet', '--evidence', '--input-zero-based', '--input-half-open', *args], check=True)
    evidence = tmp_path / 'shared.evidence'
    settings = json.loads((evidence / 'run.json').read_text())['caller']
    assert settings['merge_method'] == method
    expected_mode = args[args.index('--merge-orientation') + 1] if '--merge-orientation' in args else 'off'
    assert settings['merge_orientation'] == expected_mode
    assert settings['max_merge_gap'] == gap
    assert settings['merge_similarity_cutoff'] == cutoff
    assert settings['max_merged_stripe_width'] == 80000
    assert settings['max_merge_length_diff'] == 200000
    assert settings['min_merge_body_overlap'] == .25
    raw = tmp_path / 'shared.gstripes_raw.tsv'
    assert pd.read_table(raw).direction.value_counts().to_dict() == counts
    assert raw.read_bytes() == (evidence / 'candidates.tsv').read_bytes()
    filtered = pd.read_table(tmp_path / 'shared.gstripes_filtered.tsv')
    assert refilter(raw).stripe_id.tolist() == filtered.stripe_id.tolist()


@pytest.mark.parametrize('option,length,ids', [
    ('--min_stripe_length', 95000, [0]),
    ('--min-stripe-length', 95001, []),
])
def test_minimum_length_cli(tmp_path, option, length, ids):
    subprocess.run([sys.executable, '-m', 'gstripe.gstripe', str(EXAMPLE), str(tmp_path),
                    '--name', 'demo', '--quiet', '--input-zero-based', '--input-half-open',
                    option, str(length)], check=True)
    for kind in ['raw', 'filtered']:
        assert pd.read_table(tmp_path / f'demo.gstripes_{kind}.tsv').stripe_id.tolist() == ids


def test_legacy_threshold_cli_explains_migration(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'gstripe.gstripe', str(EXAMPLE), str(tmp_path),
                          '--merge_stripes_threshold', '10000'], capture_output=True, text=True)
    assert run.returncode == 2
    assert 'max_merge_gap' in run.stderr and 'legacy' in run.stderr
    assert 'Traceback' not in run.stderr


def test_evidence_tracks_an_original_cluster_split_between_two_rebuilt_clusters(tmp_path):
    # The cluster [95, 110] moves to [80, 95] and [110] under the existing 15 kb span rule.
    path = tmp_path / 'split.bedpe'
    rows = [(0, 95), (20, 80)] + [(a, b) for a in (0, 20) for b in (110, 150, 180, 210)]
    path.write_text(''.join(f'chr1 {a*1000} {a*1000+10000} chr1 {b*1000} {b*1000+5000} 2\n'
                            for a, b in rows + [(0, 95)]))
    caller = GraphStripeCaller(**BEDPE)
    refined = caller.candidate_pipeline(path, evidence_dir=tmp_path)
    stripe, = [s for s in refined if s.direction == 'R']
    assert len(stripe.member_ids) == 2 and stripe.n_edges == 10
    raw = pd.read_table(tmp_path / 'leaves.tsv')
    support = pd.read_table(tmp_path / 'support.tsv')
    partners = pd.read_table(tmp_path / 'partners.tsv')
    final = pd.read_table(tmp_path / 'final_leaves.tsv')
    split, = raw[raw.n_final_clusters > 1].itertuples()
    assert np.isnan(split.final_order) and np.isnan(split.final_cross_score)
    assert split.stripe_id == stripe.id
    assert set(support[support.leaf_id == split.leaf_id].final_order) == {0, 1}
    calls = final[final.stripe_id == stripe.id]
    edges = support[support.stripe_id == stripe.id].groupby('final_order')
    assert calls.loop_count.tolist() == edges.size().tolist() == [3, 2, 2, 2, 2]
    assert calls.n_edges.tolist() == edges.edge_id.nunique().tolist() == [2] * 5
    assert calls.weight.tolist() == [6, 4, 4, 4, 4]
    assert not partners.duplicated(['stage', 'stripe_id', 'cluster_index', 'partner_leaf_id']).any()
    assert set(partners.partner_leaf_id) <= set(raw.leaf_id)
    for stage, table, keys in [('raw', raw, ['raw_stripe_id', 'partial_size']),
                               ('final', final, ['stripe_id', 'final_order'])]:
        scored = partners[partners.stage == stage]
        weights = scored.groupby(['stripe_id', 'cluster_index']).local_score.mean()
        np.testing.assert_allclose(weights, table.sort_values(keys).w_score)
    assert calls.cross_score.mean() == pytest.approx(stripe.features['cross_score'].mean())
    assert calls.stripe_score.iloc[-1] == pytest.approx(stripe.features['stripe_score'][-1])
