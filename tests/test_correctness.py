"""Small graphs with exact interval boundaries, independent of BEDPE binning."""
from pathlib import Path
import subprocess
import sys

import igraph as ig
import numpy as np
import pandas as pd
import pytest

from gstripe.gstripe import GraphStripeCaller


def graph(starts=(0, 30, 80, 120), edges=((0, 1), (0, 2), (0, 3)),
          chrom='chr1', mirror=False):
    x = np.array(starts) * 1000
    if mirror:
        x = x.max() - x
    g = ig.Graph(n=len(x), edges=edges)
    g.vs['chromosome'] = chrom
    g.vs['node_id'] = list(range(len(x)))
    g.vs['start'] = x.tolist()
    g.vs['end'] = (x + 10_000).tolist()
    g.es['total_petcount'] = 1.
    g.es['n_contacts'] = 1
    return g


def fan(stripes):
    return next(s for s in stripes if len(s) == 3)


def check_scores(stripe, raw, lengths, gaps, exponent=2):
    f = stripe.features
    np.testing.assert_array_equal(f['length'], np.array(lengths) * 1000)
    np.testing.assert_array_equal(f['gap_size'], np.array(gaps) * 1000)
    raw_gap = np.maximum(0, np.log10(np.array(lengths) / np.maximum(gaps, 1)))
    np.testing.assert_allclose(f['raw_gap_score'], raw_gap)
    # Independent empirical ranks, including new scores after a merge.
    population = np.concatenate([s.features['raw_gap_score'] for s in raw])
    q = np.array([np.mean(population < r) + .5 * np.mean(population == r)
                  for r in f['raw_gap_score']])
    np.testing.assert_allclose(f['gap_score'], q)
    np.testing.assert_allclose(f['worst_gap_score'], np.minimum.accumulate(q))
    expected = [np.mean(q[:i] ** exponent) ** (1 / exponent) for i in range(1, len(q) + 1)]
    np.testing.assert_allclose(f['stripe_score'], expected)


def check_cross(stripe):
    f = stripe.features
    for i, (other, j) in enumerate(stripe.orthogonal_stripes):
        assert other is not None
        own = max(f['gap_score'][i:i+2])
        partner = min(other.features['gap_score'][j:j+2])
        assert f['l_score'][i] == pytest.approx(own)
        assert f['w_score'][i] == pytest.approx(partner)
        assert f['cross_score'][i] == pytest.approx(own / max(partner, .01))
    row = GraphStripeCaller.get_stripes_dataframe([stripe]).iloc[0]
    assert row.mean_cross_score == pytest.approx(np.mean(f['cross_score']))


def test_cross_order_and_mirror():
    caller = GraphStripeCaller()
    raw = caller.raw_pipeline({'chr1': graph()})
    check_scores(fan(raw), raw, [40, 90, 130], [20, 40, 30])
    before = {s.id: s.features['cross_score'].copy() for s in raw}
    caller.calc_stripe_features(raw[::-1])
    for s in raw:
        np.testing.assert_allclose(s.features['cross_score'], before[s.id])
        check_cross(s)
    mirrored = fan(caller.raw_pipeline({'chr1': graph(mirror=True)}))
    for k in ('gap_score', 'stripe_score', 'cross_score'):
        np.testing.assert_allclose(mirrored.features[k], fan(raw).features[k])


def test_cross_per_leaf_and_zero_floor():
    raw = GraphStripeCaller().raw_pipeline({'chr1': graph()})
    stripe = fan(raw)
    assert np.ptp(stripe.features['cross_score']) > 0
    check_cross(stripe)
    # A fixed reference can place a partner below every observed score.
    partner, j = stripe.orthogonal_stripes[-1]
    partner.features['gap_score'][j:j+2] = 0
    stripe._score_cross()
    assert stripe.features['w_score'][-1] == 0
    check_cross(stripe)


def test_missing_partner_is_an_integrity_error():
    caller = GraphStripeCaller()
    raw = caller.extract_stripes({'chr1': graph()})
    fan(raw).orthogonal_stripes[0] = (None, -1)
    with pytest.raises(ValueError, match='partner'):
        caller.calc_stripe_features(raw)


def test_all_ties_get_midrank():
    raw = GraphStripeCaller().raw_pipeline({'chr1': graph((0, 30), [(0, 1)])})
    for s in raw:
        assert s.features['gap_score'].tolist() == [.5]
        assert s.features['cross_score'].tolist() == [1.]


@pytest.mark.parametrize('mirror', [False, True])
def test_chromosome_boundary(mirror):
    graphs = {c: graph(chrom=c, mirror=mirror) for c in ('chr1', 'chr2')}
    caller = GraphStripeCaller()
    raw = caller.raw_pipeline(graphs)
    eligible = caller.filter_stripes(caller.trim_stripes(raw))
    grouped = [s for c in graphs
               for s in caller.refine_stripes([s for s in eligible if s.chromosome == c])]
    assert [s.id for s in caller.refine_stripes(eligible)] == [s.id for s in grouped]
    assert len(grouped) == 2


@pytest.mark.parametrize('mirror', [False, True])
def test_termination(mirror):
    caller = GraphStripeCaller(max_stripe_length=90_000)
    raw = caller.raw_pipeline({'chr1': graph(mirror=mirror)})
    stripe = fan(raw)
    trimmed = caller.trim_stripe(stripe)
    assert trimmed.length == 90_000
    check_scores(trimmed, raw, [40, 90], [20, 40])
    check_cross(trimmed)
    assert len(stripe) == 3
    caller.max_stripe_length = 39_999
    assert caller.trim_stripe(stripe) is None
    caller.max_stripe_length = -1
    caller.stripe_gap_threshold = 1
    single = caller.trim_stripe(stripe)
    assert len(single) == 1 and not caller.filter_stripes([single])
    caller.first_gap_threshold = 1
    assert caller.trim_stripe(stripe) is None


@pytest.mark.parametrize('mirror', [False, True])
def test_merge_rescores_against_raw_reference(mirror):
    g = graph((0, 30, 80, 110, 140, 170), [(0, 2), (0, 4), (1, 3), (1, 5)], mirror=mirror)
    caller = GraphStripeCaller(merge_method="legacy", stripe_score_holder_exponent=3)
    raw = caller.raw_pipeline({'chr1': g})
    eligible = caller.filter_stripes(caller.trim_stripes(raw))
    assert len(eligible) == 2
    merged, = caller.refine_stripes(eligible)
    assert len(merged) == 4
    check_scores(merged, raw, [90, 120, 150, 180], [40, 20, 20, 20], 3)
    check_cross(merged)
    for s in eligible:
        assert len(s) == 2


def test_quiet_stats(tmp_path):
    source = Path(__file__).parents[1] / 'examples/basic_test.bedpe'
    cmd = [sys.executable, '-m', 'gstripe.gstripe', str(source), str(tmp_path),
           '--quiet', '--stats']
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert not result.stdout and not result.stderr
    stats = pd.read_csv(tmp_path / source.name / 'feature_stats.csv', index_col=0)
    assert stats.loc['cross_score', 'count'] > 0
    assert (tmp_path / source.name / 'dist_cross_score.png').stat().st_size > 0


@pytest.mark.parametrize('method', ['legacy', 'exact-v1', 'exact'])
def test_evidence_keeps_raw_and_recomputed_scores(tmp_path, method):
    source = tmp_path / 'merge.bedpe'
    contacts = [(0, 80000), (0, 140000), (30000, 110000), (30000, 170000)]
    if method != 'legacy':
        contacts = [(a, b) for a in (0, 20000) for b in (80000, 140000)]
    source.write_text(''.join(f'chr1 {a} {a+5000} chr1 {b} {b+5000}\n'
                              for a, b in contacts))
    caller = GraphStripeCaller(input_zero_based=True, input_half_open=True,
                               merge_method=method, max_fan_cluster_gap=0, max_merge_gap=15_000,
                               merge_orientation='constituent' if method == 'exact' else 'strict')
    caller.full_pipeline(source, evidence_dir=tmp_path)
    leaves = pd.read_table(tmp_path / 'leaves.tsv')
    final = leaves[leaves.direction == 'R'].dropna(subset=['stripe_id']).sort_values('final_order')
    assert final.raw_stripe_id.nunique() == 2
    assert final.stripe_id.nunique() == 1
    assert (final.final_gap_size != final.gap_size).any()
    row = pd.read_table(tmp_path / 'candidates.tsv').query("direction == 'R'").iloc[0]
    assert row.stripe_score == pytest.approx(final.final_stripe_score.iloc[-1])
    assert row.mean_cross_score == pytest.approx(final.final_cross_score.mean())
    assert leaves.loc[leaves.stripe_id.isna(), 'final_gap_score'].isna().all()


def test_explicit_and_legacy_input_flags(tmp_path):
    source = Path(__file__).parents[1] / 'examples/basic_test.bedpe'
    outputs = []
    for flags in ([], ['--input_zero_based', '--input_half_open'], ['--fix_bin_start']):
        cmd = [sys.executable, '-m', 'gstripe.gstripe', str(source), str(tmp_path),
               '--quiet', *flags]
        subprocess.run(cmd, check=True)
        outputs.append(pd.read_table(tmp_path / (source.name + '.gstripes_raw.tsv')))
        log = (tmp_path / (source.name + '.gstripe.log')).read_text()
        assert 'max_fan_cluster_span=20000' in log and 'max_merged_stripe_width=80000' in log
        assert 'max_workers' not in log and 'max_stripe_width' not in log
    assert outputs[0].start.tolist() == [5000, 5000]
    assert outputs[1].start.tolist() == [10000, 10000]
    pd.testing.assert_frame_equal(outputs[1], outputs[2])


def test_exact_v1_shared_anchor_keeps_first_edge_partner():
    # The first cluster combines two adjacent leaves. Each edge has its own
    # raw partner, and the historical rule chooses the first edge.
    caller = GraphStripeCaller(max_fan_cluster_gap=0, merge_method='exact-v1')
    raw = caller.raw_pipeline({'chr1': graph((0, 30, 40, 100))})
    stripe = next(s for s in raw if s.direction == 'R')
    cluster = stripe.loop_clusters[0]
    assert len(cluster.edge_ids) == 2
    partner, j = stripe.orthogonal_stripes[0]
    assert cluster.edge_ids[0] in partner.loop_clusters[j].edge_ids
    assert stripe.features['loop_count'].tolist() == [2, 1]
    check_cross(stripe)


@pytest.mark.parametrize('distance, expected', [(5, 2), (10, 1), (30, 1), (75, 2)])
def test_historical_merge_eligibility(distance, expected):
    # Overlap fails the historical zero threshold. Separated anchors remain
    # eligible up to the combined width limit in legacy mode.
    caller = GraphStripeCaller(max_fan_cluster_gap=0, max_fan_cluster_span=0, merge_method="legacy")
    g = graph((0, distance, 100, 130, 170, 200), [(0, 2), (0, 4), (1, 3), (1, 5)])
    raw = caller.raw_pipeline({'chr1': g})
    eligible = caller.filter_stripes(caller.trim_stripes(raw))
    assert len(eligible) == 2
    assert len(caller.refine_stripes(eligible)) == expected


def test_repeated_merge_reuses_original_distribution():
    caller = GraphStripeCaller(merge_method="legacy")
    g = graph((0, 20, 40, 100, 130, 160, 190, 220, 250),
              [(0, 3), (0, 6), (1, 4), (1, 7), (2, 5), (2, 8)])
    raw = caller.raw_pipeline({'chr1': g})
    eligible = caller.filter_stripes(caller.trim_stripes(raw))
    assert len(eligible) == 3
    merged, = caller.refine_stripes(eligible)
    check_scores(merged, raw, [110, 140, 170, 200, 230, 260], [50, 20, 20, 20, 20, 20])
    check_cross(merged)


@pytest.mark.parametrize('mirror', [False, True])
def test_exact_v1_merge_rescores_without_changing_leaf_partners(mirror):
    g = graph((0, 20, 40, 100, 150), [(a, b) for a in range(3) for b in (3, 4)], mirror=mirror)
    caller = GraphStripeCaller(stripe_score_holder_exponent=3, merge_method='exact-v1')
    raw = caller.raw_pipeline({'chr1': g})
    direction = 'L' if mirror else 'R'
    eligible = [s for s in caller.filter_stripes(raw) if s.direction == direction]
    assert len(eligible) == 3
    expected = {leaf: partner for s in eligible
                for leaf, partner in zip(s.loop_clusters, s.orthogonal_stripes)}
    merged, = caller.refine_stripes(eligible[::-1])
    assert merged.id == min(s.id for s in eligible)
    assert merged.width == 50_000 and merged.n_leafs == 2 and merged.n_edges == 6
    assert dict(zip(merged.loop_clusters, merged.orthogonal_stripes)) == expected
    check_scores(merged, raw, [110, 110, 110, 160, 160, 160], [50, 0, 0, 40, 0, 0], 3)
    check_cross(merged)
    assert all(len(s) == 2 for s in eligible)
    assert len(caller.refine_stripes(eligible, max_length_diff=0)) == 3


def test_exact_similarity_uses_only_retained_vertices():
    g = graph((0, 20, 100, 140, 180, 220), [(a, b) for a in range(2) for b in range(2, 6)])
    caller = GraphStripeCaller(merge_orientation='constituent')
    raw = caller.raw_pipeline({'chr1': g})
    a, b = [s for s in raw if s.direction == 'R']
    assert len(caller.refine_stripes([a, b])) == 1
    # Trimming one stripe reduces the shared fraction from 4/4 to exactly 2/4.
    # Even though the original fans share all partners, merging now ties a split.
    trimmed = a.trim(2)
    assert caller.refine_stripes([b, trimmed]) == [trimmed, b]


def test_exact_refinement_separates_chromosomes_and_directions():
    graphs = {chrom: graph((0, 20, 100, 120), [(a, b) for a in (0, 1) for b in (2, 3)], chrom)
              for chrom in ('chr10', 'chr2')}
    caller = GraphStripeCaller(merge_orientation='constituent')
    eligible = caller.filter_stripes(caller.raw_pipeline(graphs))
    result = caller.refine_stripes(reversed(eligible))
    assert [(str(s.direction), s.chromosome, s.n_edges) for s in result] == [
        ('L', 'chr2', 4), ('L', 'chr10', 4), ('R', 'chr2', 4), ('R', 'chr10', 4)
    ]


@pytest.mark.parametrize("mirror", [False, True])
def test_rebuild_uses_retained_edges_once_and_preserves_distal_support(mirror):
    g = graph((0, 20, 40, 100, 150, 200, 250),
              [(a, b) for a in range(3) for b in range(3, 7)], mirror=mirror)
    caller = GraphStripeCaller(stripe_score_holder_exponent=3)
    raw = caller.raw_pipeline({'chr1': g})
    a, b, c = [s for s in raw if s.direction == ('L' if mirror else 'R')]
    parents = [a.trim(3), b.trim(3), c]
    result, = caller.refine_stripes(reversed(parents))
    assert result.member_ids == tuple(sorted(s.id for s in parents))
    assert result.n_leafs == len(result) == 4 and result.n_edges == 10
    assert result.features['loop_count'].tolist() == [3, 3, 3, 1]
    assert result.features['weight'].tolist() == [3, 3, 3, 1]
    expected = {eid: partner for s in parents for leaf in s.loop_clusters
                for eid, partner in zip(leaf.edge_ids, leaf.edge_partners)}
    observed = {eid: partner for leaf in result.loop_clusters
                for eid, partner in zip(leaf.edge_ids, leaf.edge_partners)}
    assert expected == observed and len(observed) == 10
    check_scores(result, raw, [110, 160, 210, 260], [50, 40, 40, 40], 3)
    assert result._reference is a._reference
    for i, leaf in enumerate(result.loop_clusters):
        across = np.mean([min(s.features['gap_score'][j:j+2]) for s, j in set(leaf.edge_partners)])
        assert result.features['w_score'][i] == pytest.approx(across)
    assert len(a) == len(b) == len(c) == 4


def test_rebuild_clusters_nearby_distinct_vertices():
    caller = GraphStripeCaller(merge_orientation="constituent")
    g = graph((0, 20, 80, 95, 140, 180, 220), [(a, b) for a in (0, 1) for b in (4, 5, 6)]
              + [(0, 2), (1, 3)])
    raw = caller.raw_pipeline({'chr1': g})
    parents = [s for s in raw if s.direction == 'R']
    merged, = caller.refine_stripes(parents)
    assert merged.n_leafs == 5 and len(merged) == 4
    assert {v.index for v in merged.loop_clusters[0].leafs} == {2, 3}
    assert [len(lc.edges) for lc in merged.loop_clusters] == [2] * 4


def test_unique_raw_positions_before_denominator_floor_and_edge_order():
    # A,A,B are three edges hitting two distinct orthogonal positions.
    g = graph((0, 10, 90, 105, 150), [(0, 2), (1, 2), (0, 3), (0, 4)])
    caller = GraphStripeCaller(max_fan_cluster_gap=10_000)
    raw = caller.raw_pipeline({'chr1': g})
    s, = [s for s in raw if s.direction == 'R']
    lc = s.loop_clusters[0]
    assert len(lc.edge_partners) == 3 and len(s.scoring_partners(0)) == 2
    (a, i), (b, j) = s.scoring_partners(0)
    assert a is not b
    a.features['gap_score'][i] = 0.
    b.features['gap_score'][j] = .6
    s.features['gap_score'][:] = [.3, .4]
    for _ in range(2):
        s._score_cross()
        assert s.features['w_score'][0] == pytest.approx(.3)
        assert s.features['cross_score'][0] == pytest.approx(.4 / .3)
        lc.edge_partners = lc.edge_partners[::-1]
    b.features['gap_score'][j] = .008
    s._score_cross()
    assert s.features['w_score'][0] == pytest.approx(.004)
    assert s.features['cross_score'][0] == pytest.approx(40.)


def test_orientation_reoptimizes_before_output_selection():
    g = graph((0, 20, 40, 100, 150), [(a, b) for a in range(3) for b in (3, 4)])
    g.vs['end'] = [10_000, 30_000, 50_000, 120_000, 170_000]
    c = GraphStripeCaller()
    raw = c.raw_pipeline({'chr1': g})
    parents = [s for s in c.filter_stripes(raw) if s.direction == 'R']
    triple = c.reconstruct_stripe(parents)
    assert c.merge_rejection(triple) is None
    assert [s.member_ids for s in c.refine_stripes(parents)] == [(0, 1, 2)]
    c.merge_orientation = "strict"
    assert c.merge_rejection(triple) == "orientation"  # 20/50 fails, 20/30 passes
    assert [s.member_ids for s in c.refine_stripes(parents)] == [(0,), (1, 2)]
    c.merge_orientation = "constituent"
    c.min_stripe_score = c.min_cross_score = 1000.
    merged, = c.refine_stripes(parents)
    assert merged.member_ids == (0, 1, 2)
    assert c.select_output([merged]) == []


@pytest.mark.parametrize("orientation", ["off", "strict", "constituent"])
def test_length_limit_applies_to_rebuilt_candidate(orientation):
    g = graph((0, 20, 80, 100, 120, 140), [(a, b) for a in (0, 1) for b in (2, 3, 4, 5) if a or b < 5])
    c = GraphStripeCaller(max_stripe_length=130_000, merge_orientation=orientation)
    parents = [s for s in c.raw_pipeline({'chr1': g}) if s.direction == 'R']
    assert [s.length for s in parents] == [130_000, 130_000]
    proposal = c.reconstruct_stripe(parents)
    assert proposal.length == 150_000 and c.merge_rejection(proposal) == "trimming"
    assert c.refine_stripes(parents) == parents
    c.max_stripe_length = 150_000
    assert len(c.refine_stripes(parents)) == 1
    first, *later = proposal.features['gap_score']
    c.first_gap_threshold = first
    c.stripe_gap_threshold = min(later)
    assert c.merge_rejection(proposal) is None
    c.first_gap_threshold = np.nextafter(first, np.inf)
    assert c.merge_rejection(proposal) == "trimming"
    c.first_gap_threshold = 0
    c.stripe_gap_threshold = np.nextafter(min(later), np.inf)
    assert c.merge_rejection(proposal) == "trimming"


def test_rebuilt_group_requires_two_distal_clusters():
    g = graph((0, 20, 80, 95), [(a, b) for a in range(2) for b in (2, 3)])
    c = GraphStripeCaller(min_stripe_length=0)
    parents = [s for s in c.raw_pipeline({'chr1': g}) if s.direction == "R"]
    merged = c.reconstruct_stripe(parents)
    assert len(merged) == 1 and merged.n_edges == 4 and merged.n_leafs == 2
    assert c.merge_rejection(merged) == "clusters"
    assert not c.filter_stripes(parents)


@pytest.mark.parametrize('mirror', [False, True])
def test_parent_orientation_is_diagnostic_by_default(mirror):
    g = graph((0, 5, 15, 100, 145), [(a, b) for a in range(3) for b in (3, 4)], mirror=mirror)
    g.vs['end'] = [x + 5000 for x in g.vs['start']]
    c = GraphStripeCaller()
    parent, = [s for s in c.raw_pipeline({'chr1': g}) if s.direction == ('L' if mirror else 'R')]
    np.testing.assert_array_equal(parent.features['orientation_score'], [.25, .25])
    assert parent.n_edges == 6 and parent.n_leafs == len(parent) == 2
    assert c.filter_stripes([parent]) == [parent]
    for mode in ('strict', 'constituent'):
        assert GraphStripeCaller(merge_orientation=mode).filter_stripes([parent]) == []


def test_inclusive_minimum_length_for_parents_and_proposals():
    g = graph((0, 20, 80, 100, 120, 140), [(a, b) for a in (0, 1) for b in (2, 3, 4, 5) if a or b < 5])
    c = GraphStripeCaller(min_stripe_length=130_000)
    parents = [s for s in c.raw_pipeline({'chr1': g}) if s.direction == 'R']
    assert c.filter_stripes(parents) == parents
    c.min_stripe_length += 1
    assert not c.filter_stripes(parents)
    merged = c.reconstruct_stripe(parents)
    c.min_stripe_length = merged.length
    assert c.merge_rejection(merged) is None
    c.min_stripe_length += 1
    assert c.merge_rejection(merged) == 'length'


@pytest.mark.parametrize('bad', [-1, 1.5, True])
def test_invalid_minimum_length(bad):
    with pytest.raises(ValueError, match='min_stripe_length'):
        GraphStripeCaller(min_stripe_length=bad)


@pytest.mark.parametrize('mirror', [False, True])
def test_first_gap_is_independent_of_later_termination(mirror):
    c = GraphStripeCaller(first_cluster_weight=0, first_gap_threshold=.5, stripe_gap_threshold=.75)
    s = fan(c.raw_pipeline({'chr1': graph(mirror=mirror)}))
    np.testing.assert_allclose(s.features['gap_score'], [.5, .75, 11/12])
    assert c.trim_stripe(s) is s  # Equality passes at both thresholds.
    assert s.features['stripe_score'][1] == pytest.approx(.75)
    # First eligibility is still required even when its averaging weight is zero.
    c.first_gap_threshold = np.nextafter(.5, 1)
    assert c.trim_stripe(s) is None
    c.first_gap_threshold = 0
    c.stripe_gap_threshold = np.nextafter(.75, 1)
    assert len(c.trim_stripe(s)) == 1


@pytest.mark.parametrize('mirror', [False, True])
def test_stop_before_interruption_and_rescore_retained_edges(mirror):
    g = graph((0, 30, 70, 600, 630), [(0, i) for i in range(1, 5)], mirror=mirror)
    c = GraphStripeCaller(first_cluster_weight=.5, stripe_score_holder_exponent=1,
                          stripe_gap_threshold=.4)
    raw = c.raw_pipeline({'chr1': g})
    s, = [s for s in raw if len(s) == 4]
    np.testing.assert_allclose(s.features['gap_score'], [.625, .8125, .3125, .9375])
    cut = c.trim_stripe(s)
    assert len(cut) == 2 and cut.length == 80000
    np.testing.assert_allclose(cut.features['stripe_score'], [.625, .75])
    assert cut._reference is s._reference
    check_cross(cut)
    assert len(s) == 4


@pytest.mark.parametrize('mirror', [False, True])
def test_termination_rechecks_first_gap_after_anchor_shrinks(mirror):
    g = graph((0, 10, 40, 90, 160), [(0, 2), (0, 3), (1, 4)], mirror=mirror)
    c = GraphStripeCaller(first_gap_threshold=.5, max_stripe_length=100000)
    s = fan(c.raw_pipeline({'chr1': g}))
    assert s.width == 20000 and s.features['gap_score'][0] >= .5
    assert s.trim(2).width == 10000 and s.trim(2).features['gap_score'][0] < .5
    assert c.trim_stripe(s) is None


@pytest.mark.parametrize('weight', [0., .5, 1.])
def test_rebuilt_stripe_reweights_only_the_first_reconstructed_cluster(weight):
    g = graph((0, 20, 80, 120, 200), [(a, b) for a in range(2) for b in (2, 3, 4)])
    c = GraphStripeCaller(first_cluster_weight=weight, merge_orientation='constituent')
    raw = c.raw_pipeline({'chr1': g})
    parents = [s for s in raw if s.direction == 'R']
    merged, = c.refine_stripes(parents)
    assert len(merged.member_ids) == 2
    q = merged.features['gap_score']
    assert len(q) == 3
    expected = [q[0], np.sqrt((weight*q[0]**2 + q[1]**2)/(weight+1)),
                np.sqrt((weight*q[0]**2 + q[1]**2 + q[2]**2)/(weight+2))]
    np.testing.assert_allclose(merged.features['stripe_score'], expected)
    assert merged._reference is parents[0]._reference


@pytest.mark.parametrize('local,along,across', [
    ('asymmetric', max, min), ('mean', np.mean, np.mean), ('max', max, max), ('min', min, min)
])
@pytest.mark.parametrize('aggregation', ['mean_of_ratios', 'ratio_of_means'])
@pytest.mark.parametrize('mirror', [False, True])
def test_cross_variants_on_raw_trimmed_and_rebuilt_stripes(local, along, across, aggregation, mirror):
    g = graph((0, 20, 40, 100, 150, 200, 250),
              [(a, b) for a in range(3) for b in range(3, 7)], mirror=mirror)
    caller = GraphStripeCaller(cross_local_method=local, cross_aggregation=aggregation)
    raw = caller.raw_pipeline({'chr1': g})
    a, b, c = [s for s in raw if s.direction == ('L' if mirror else 'R')]
    # Derivation must reuse both choices from the original fitted reference.
    caller.cross_local_method = 'min'
    caller.cross_aggregation = 'mean_of_ratios'
    trimmed = a.trim(3)
    merged, = caller.refine_stripes([trimmed, b.trim(3), c])
    assert len(merged.member_ids) == 3
    for s in [*raw, trimmed, merged]:
        q = s.features['gap_score']
        expected_l = np.array([along(q[i:i+2]) for i in range(len(s))])
        expected_w = np.array([np.mean([across(other.features['gap_score'][j:j+2])
                                        for other, j in set(leaf.edge_partners)]) for leaf in s.loop_clusters])
        expected_r = expected_l / np.maximum(expected_w, .01)
        np.testing.assert_allclose(s.features['l_score'], expected_l)
        np.testing.assert_allclose(s.features['w_score'], expected_w)
        np.testing.assert_allclose(s.features['cross_score'], expected_r)
        expected = (expected_r.mean() if aggregation == 'mean_of_ratios'
                    else expected_l.mean() / max(.01, expected_w.mean()))
        assert s.aggregate_cross_score == pytest.approx(expected)
        assert caller.get_stripes_dataframe([s]).iloc[0].mean_cross_score == pytest.approx(expected)
    caller.min_stripe_score = 0
    caller.min_cross_score = merged.aggregate_cross_score
    assert caller.select_output([merged]) == [merged]
    caller.min_cross_score = np.nextafter(caller.min_cross_score, np.inf)
    assert caller.select_output([merged]) == []
    assert caller.filter_stripes([merged], min_cross_score=caller.min_cross_score) == []
