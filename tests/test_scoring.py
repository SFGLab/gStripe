"""Empirical gap ranks, boundary measurements and portable input references."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from gstripe.gstripe import GraphStripeCaller
from gstripe.scoring import GapReference, GapSettings


BEDPE = dict(input_zero_based=True, input_half_open=True)
EXAMPLE = Path(__file__).parents[1] / 'examples/basic_test.bedpe'
SETTINGS = GapSettings(1000, 5000, 5000, 15000, 20000)


def test_midrank_step_function_and_portable_counts(tmp_path):
    ref = GapReference.fit([.2, .5, .2, .9, .1, .2], SETTINGS)
    path = tmp_path / 'ref.json'
    ref.save(path)
    restored = GapReference.load(path, SETTINGS)
    assert restored.size == 6
    for table in (ref, restored):
        np.testing.assert_array_equal(table.percentile([0, .1, .2, .3, .5, .9, 1]),
                                      [0, .5/6, 2.5/6, 4/6, 4.5/6, 5.5/6, 1])
        assert not table.values.flags.writeable and not table.cumulative.flags.writeable


@pytest.mark.parametrize('bad', [
    {'values': [0.2, 0.1]}, {'values': [0.2, 0.2]}, {'values': [0., float('nan')]},
    {'cumulative': [0, 1, 1]}, {'cumulative': [0, 2]}, {'cumulative': [0, 1, 2.1]},
    {'format': 'unknown'},
])
def test_bad_saved_reference(tmp_path, bad):
    path = tmp_path / 'ref.json'
    GapReference.fit([.1, .2], SETTINGS).save(path)
    path.write_text(json.dumps({**json.loads(path.read_text()), **bad}))
    with pytest.raises(ValueError, match='Cannot load gap reference'):
        GapReference.load(path, SETTINGS)


@pytest.mark.parametrize('change', [
    dict(data_bin_size=10000), dict(gap_floor_bp=5000), dict(max_loop_cluster_gap=9000),
    dict(max_fan_cluster_gap=12000), dict(max_fan_cluster_span=25000),
])
def test_incompatible_settings_rejected(tmp_path, change):
    path = tmp_path / 'ref.json'
    GapReference.fit([.1, .2], SETTINGS).save(path)
    caller = GraphStripeCaller(**BEDPE, gap_reference=path, **change)
    with pytest.raises(ValueError, match='Incompatible gap reference'):
        caller.raw_pipeline(EXAMPLE)


@pytest.mark.parametrize('floor', [0, -1, 2.5])
def test_positive_integer_floor(floor):
    with pytest.raises(ValueError, match='gap_floor_bp'):
        GraphStripeCaller(gap_floor_bp=floor).raw_pipeline({})


def test_empty_input_and_reset(tmp_path):
    caller = GraphStripeCaller(**BEDPE)
    caller.raw_pipeline(EXAMPLE)
    assert caller.fitted_gap_reference.size > 0
    assert not caller.raw_pipeline({}) and caller.fitted_gap_reference is None
    path = tmp_path / 'empty.json'
    with pytest.raises(ValueError, match='without raw clusters'):
        GraphStripeCaller(save_gap_reference=path).raw_pipeline({})
    assert not path.exists()
    with pytest.raises(ValueError, match='Cannot load gap reference'):
        GraphStripeCaller(gap_reference=path).raw_pipeline({})


@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('floor', [1000, 5000])
def test_overlapping_first_cluster_and_rebuilt_gap(mirror, floor):
    # Two fans originally separated by 20 kb. The first distal interval of
    # the first fan lies within the rebuilt anchor span.
    pairs = [(0, 10), (0, 70), (0, 110), (20, 70), (20, 110)]
    def at(x):
        return 1000 * (110 - x if mirror else x)
    df = pd.DataFrame([('chr1', at(a), at(a)+5000, 'chr1', at(b), at(b)+5000)
                       for a, b in pairs],
                      columns='chromosome_A start_A end_A chromosome_B start_B end_B'.split())
    c = GraphStripeCaller(**BEDPE, gap_floor_bp=floor)
    raw = c.raw_pipeline(df)
    parents = [s for s in raw if s.direction == ('L' if mirror else 'R')]
    assert len(parents) == 2
    merged = c.reconstruct_stripe(parents)
    assert merged.features['length'].tolist() == [15000, 75000, 115000]
    assert merged.features['gap_size'].tolist() == [0, 55000, 35000]
    assert merged.features['raw_gap_score'][0] == pytest.approx(np.log10(15000/floor))
    assert merged._reference.gaps is c.fitted_gap_reference
    trimmed = merged.trim(2)
    assert trimmed._reference is merged._reference
    np.testing.assert_allclose(trimmed.features['raw_gap_score'], merged.features['raw_gap_score'][:2])


def test_fixed_reference_does_not_refit_and_counts_singletons(tmp_path):
    path = tmp_path / 'ref.json'
    c = GraphStripeCaller(**BEDPE, save_gap_reference=path)
    raw = c.raw_pipeline(EXAMPLE)
    assert c.fitted_gap_reference.size == sum(len(s) for s in raw)
    assert any(len(s) == 1 for s in raw)
    before = path.read_bytes()
    source = tmp_path / 'single.bedpe'
    source.write_text('chr1 0 5000 chr1 5000 10000\n')
    fixed = GraphStripeCaller(**BEDPE, gap_reference=path)
    stripe = fixed.raw_pipeline(source)[0]
    assert stripe.features['gap_size'].tolist() == [0]
    assert fixed.fitted_gap_reference.size == c.fitted_gap_reference.size
    assert stripe.features['gap_score'][0] == c.fitted_gap_reference.percentile(1.)
    assert stripe.features['gap_score'][0] != .5
    assert GraphStripeCaller(**BEDPE).raw_pipeline(source)[0].features['gap_score'][0] == .5
    assert path.read_bytes() == before


def test_cli_reference_round_trip(tmp_path):
    path = tmp_path / 'ref.json'
    for mode, option in [('input', '--save-gap-reference'), ('fixed', '--gap_reference')]:
        out = tmp_path / mode
        subprocess.run([sys.executable, '-m', 'gstripe.gstripe', str(EXAMPLE), str(out),
                        '--name', 'sample', '--fix_bin_start', '--gap-floor-bp', '2500',
                        '--evidence', '--quiet', option, str(path)], check=True)
        meta = json.loads((out / 'sample.evidence/run.json').read_text())
        assert meta['caller']['gap_floor_bp'] == 2500
        assert meta['gap_scoring']['reference'] == mode
        assert meta['gap_scoring']['observations'] > 0
    for name in ['sample.gstripes_raw.tsv', 'sample.gstripes_filtered.tsv',
                 'sample.evidence/leaves.tsv', 'sample.evidence/final_leaves.tsv']:
        assert (tmp_path/'input'/name).read_bytes() == (tmp_path/'fixed'/name).read_bytes()


def test_old_quantile_setting_cannot_change_trim_threshold():
    with pytest.raises(ValueError, match='n_quantile_levels'):
        GraphStripeCaller(n_quantile_levels=50)


def test_refuse_overwriting_the_input(tmp_path):
    source = tmp_path / 'loops.bedpe'
    source.write_bytes(EXAMPLE.read_bytes())
    with pytest.raises(ValueError, match='overwrite'):
        GraphStripeCaller(**BEDPE, save_gap_reference=source).raw_pipeline(source)
    assert source.read_bytes() == EXAMPLE.read_bytes()


@pytest.mark.parametrize('p', [1., 2., 3.])
@pytest.mark.parametrize('weight', [0., .5, 1., 2.])
def test_cumulative_continuity_matches_weighted_average(p, weight):
    from gstripe.scoring import cumulative_stripe_scores
    values = np.array([[.2, .5, .8], [.8, .2, .3], [0., 0., 1.]])
    original = values.copy()
    scores = cumulative_stripe_scores(values, p, weight)
    for i, row in enumerate(values):
        expected = [row[0]] + [np.average(row[:k]**p, weights=[weight] + [1.]*(k-1))**(1/p)
                               for k in (2, 3)]
        np.testing.assert_allclose(scores[i], expected)
        np.testing.assert_allclose(cumulative_stripe_scores(row, p, weight), expected)
    np.testing.assert_array_equal(values, original)


@pytest.mark.parametrize('key,invalid', [
    ('first_cluster_weight', -1), ('first_cluster_weight', np.inf),
    ('stripe_score_holder_exponent', 0), ('stripe_score_holder_exponent', np.nan),
    ('first_gap_threshold', -.1), ('first_gap_threshold', np.nan),
    ('stripe_gap_threshold', 1.1), ('stripe_gap_threshold', -1),
])
def test_continuity_option_validation(key, invalid):
    with pytest.raises(ValueError, match=key):
        GraphStripeCaller(**{key: invalid})


def test_independent_continuity_cli_and_evidence(tmp_path):
    source = tmp_path / 'contacts.bedpe'
    source.write_text(''.join(f'chr1 0 10000 chr1 {b} {b+10000}\n'
                              for b in (30000, 70000, 600000, 630000)))
    subprocess.run([sys.executable, '-m', 'gstripe.gstripe', str(source), str(tmp_path),
                    '--name', 'sample', '--fix_bin_start', '--evidence', '--quiet',
                    '--first_cluster_weight', '.5', '--stripe-score-holder-exponent', '1',
                    '--first-gap-threshold', '.6', '--stripe_gap_threshold', '.4'], check=True)
    evidence = tmp_path / 'sample.evidence'
    options = json.loads((evidence/'run.json').read_text())['caller']
    assert options['first_cluster_weight'] == .5 and options['stripe_score_holder_exponent'] == 1
    assert options['first_gap_threshold'] == .6 and options['stripe_gap_threshold'] == .4
    candidate, = pd.read_table(evidence/'candidates.tsv').itertuples()
    assert candidate.n_loop_clusters == 2 and candidate.stripe_score == pytest.approx(.75)
    leaves = pd.read_table(evidence/'leaves.tsv').query("direction == 'R'")
    assert leaves.stripe_id.notna().tolist() == [True, True, False, False]
    final = pd.read_table(evidence/'final_leaves.tsv')
    np.testing.assert_allclose(final.stripe_score, [.625, .75])


@pytest.mark.parametrize('key', ['cross_local_method', 'cross_aggregation'])
def test_invalid_cross_method(key):
    with pytest.raises(ValueError, match=key):
        GraphStripeCaller(**{key: 'invalid'})
    caller = GraphStripeCaller()
    setattr(caller, key, 'invalid')
    with pytest.raises(ValueError, match=key):
        caller.calc_stripe_features([])


@pytest.mark.parametrize('local,expected', [('asymmetric', 8/3), ('mean', 1), ('max', 1), ('min', 1)])
def test_identical_local_continuity(local, expected):
    from gstripe.scoring import local_continuity
    along = local_continuity(.8, .3, local)
    across = local_continuity(.8, .3, local, orthogonal=True)
    assert along / across == pytest.approx(expected)


@pytest.mark.parametrize('across,ratios,pooled', [
    ([.99, 0.], 0.5 * (.75/.99 + 75), .75/.495),
    ([.002, .012], 0.5 * (75 + .75/.012), 75),
    ([.5, .5], 1.5, 1.5),
])
def test_aggregation_floors_only_at_division(across, ratios, pooled):
    from gstripe.scoring import aggregate_cross_score
    f = dict(l_score=np.array([.75, .75]), w_score=np.array(across),
             cross_score=.75 / np.maximum(across, .01))
    assert aggregate_cross_score(f, 'mean_of_ratios') == pytest.approx(ratios)
    assert aggregate_cross_score(f, 'ratio_of_means') == pytest.approx(pooled)


def test_cross_cli_evidence_refilter_and_partners(tmp_path):
    from gstripe.evidence import refilter
    subprocess.run([sys.executable, '-m', 'gstripe.gstripe', str(EXAMPLE), str(tmp_path),
                    '--name', 'demo', '--quiet', '--evidence', '--input-zero-based', '--input-half-open',
                    '--cross-local-method', 'mean', '--cross_aggregation', 'ratio_of_means'], check=True)
    path = tmp_path / 'demo.evidence'
    metadata = json.loads((path/'run.json').read_text())
    assert metadata['score_semantics']['mean_cross_score'] == 'ratio_of_means'
    assert metadata['caller']['cross_local_method'] == 'mean'
    raw = pd.read_table(path/'leaves.tsv').set_index('leaf_id')
    following = raw.groupby('raw_stripe_id').gap_score.shift(-1).fillna(raw.gap_score)
    partners = pd.read_table(path/'partners.tsv')
    np.testing.assert_allclose(partners.local_score, ((raw.gap_score + following)/2).loc[partners.partner_leaf_id])
    scores = pd.read_table(path/'cross_scores.tsv')
    for stage, leaf, key, filename in [('raw', raw, 'raw_stripe_id', 'raw.tsv'),
                                       ('final', pd.read_table(path/'final_leaves.tsv'), 'stripe_id', 'candidates.tsv')]:
        table = scores[scores.stage == stage].set_index('stripe_id').sort_index()
        by_id = leaf.groupby(key)
        np.testing.assert_allclose(table.mean_l, by_id.l_score.mean())
        np.testing.assert_allclose(table.mean_w, by_id.w_score.mean())
        np.testing.assert_allclose(table.mean_of_ratios, by_id.cross_score.mean())
        np.testing.assert_allclose(table.ratio_of_means, table.mean_l / table.mean_w.clip(lower=.01))
        exported = pd.read_table(path/filename).set_index('stripe_id').sort_index()
        np.testing.assert_allclose(exported.mean_cross_score, table.ratio_of_means)
    assert not np.allclose(table.ratio_of_means, table.mean_of_ratios)
    filtered = pd.read_table(tmp_path/'demo.gstripes_filtered.tsv')
    pd.testing.assert_frame_equal(filtered, refilter(path/'candidates.tsv').reset_index(drop=True))
