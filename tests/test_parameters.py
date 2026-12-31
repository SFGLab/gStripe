"""Validation at the caller, sweep and saved-candidate interfaces."""
from dataclasses import asdict
import json
import sys

import numpy as np
import pytest

from gstripe import evidence, gstripe
from gstripe.gstripe import GraphStripeCaller


@pytest.mark.parametrize('name', [
    'data_bin_size', 'gap_floor_bp', 'max_loop_cluster_gap', 'max_merge_gap',
    'max_merged_stripe_width', 'max_merge_length_diff',
])
@pytest.mark.parametrize('bad', [-1, 0.5, True, np.nan])
def test_invalid_distances(name, bad):
    with pytest.raises(ValueError, match=name):
        GraphStripeCaller(**{name: bad})


@pytest.mark.parametrize('bad', [-2, 0, 19999, 20000.5, -1.0, False])
def test_maximum_full_length(bad):
    with pytest.raises(ValueError, match='max_stripe_length'):
        GraphStripeCaller(max_stripe_length=bad)


def test_inclusive_limits_and_signed_legacy_overlap():
    GraphStripeCaller(min_stripe_length=20000, max_stripe_length=20000,
                      max_loop_cluster_gap=0, max_merged_stripe_width=0, max_merge_length_diff=0)
    GraphStripeCaller(merge_method='legacy', merge_stripes_threshold=-100)
    with pytest.raises(ValueError, match='max_merged_stripe_width'):
        GraphStripeCaller(merge_method='legacy', max_merged_stripe_width=-1)
    with pytest.raises(ValueError, match='max_merge_length_diff'):
        GraphStripeCaller().refine_stripes([], max_length_diff=-1)


def test_numpy_sweep_settings_are_serializable(tmp_path):
    source = tmp_path / 'loops.bedpe'
    source.write_text('chr1 1 5000 chr1 100001 105000\n')
    ref = tmp_path / 'ref.json'
    caller = GraphStripeCaller(max_loop_cluster_gap=np.int64(10000), save_gap_reference=ref)
    caller.min_cross_score = np.float32(1.25)
    caller.full_pipeline(source, evidence_dir=tmp_path)
    assert json.loads(ref.read_text())['settings']['max_loop_cluster_gap'] == 10000
    settings = json.loads((tmp_path / 'run.json').read_text())['caller']
    assert settings['min_cross_score'] == 1.25
    assert 'max_stripe_width' not in settings


def test_repeated_distal_vertex_cannot_split(tmp_path):
    source = tmp_path / 'repeated.bedpe'
    source.write_text('chr1 0 5000 chr1 100000 105000\n'
                      'chr1 5000 10000 chr1 100000 105000\n'
                      'chr1 1000000 1005000 chr1 2000000 2005000\n')
    caller = GraphStripeCaller(input_zero_based=True, input_half_open=True)
    for gap in (15000, 0):
        caller.max_loop_cluster_gap = gap
        raw = caller.raw_pipeline(source)
        stripe, = [s for s in raw if s.direction == 'R' and s.n_edges == 2]
        assert len(stripe) == stripe.n_leafs == 1
        assert not caller.filter_stripes([stripe])
    caller.max_loop_cluster_gap = -1
    with pytest.raises(ValueError, match='max_loop_cluster_gap'):
        caller.full_pipeline(source)
    with pytest.raises(ValueError, match='max_loop_cluster_gap'):
        caller.cluster_loops(stripe.fans)


@pytest.mark.parametrize('key', ['min_stripe_score', 'min_cross_score'])
@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf, -0.01, True, '0.5'])
def test_final_cutoffs_rejected_before_io_and_after_mutation(key, bad, tmp_path):
    kwargs = {key: bad}
    with pytest.raises(ValueError, match=key):
        GraphStripeCaller(**kwargs)
    with pytest.raises(ValueError, match=key):
        evidence.refilter(tmp_path / 'missing.tsv', **kwargs)
    caller = GraphStripeCaller()
    with pytest.raises(ValueError, match=key):
        caller.filter_stripes([], **kwargs)
    setattr(caller, key, bad)
    with pytest.raises(ValueError, match=key):
        caller.select_output([])
    with pytest.raises(ValueError, match=key):
        caller.full_pipeline(tmp_path / 'missing.bedpe', evidence_dir=tmp_path)


@pytest.mark.parametrize('option', [
    '--max_workers=1', '--force_multiprocessing', '--max_stripe_width=40000',
    '--max_loop_cluster_gap=-1', '--max-stripe-length=-2', '--min_stripe_score=nan',
    '--min-cross-score=inf', '--skiprows=-2', '--petcount-col=5', '--loglevel=bad',
])
def test_cli_rejects_bad_options_before_creating_output(option, monkeypatch, tmp_path, capsys):
    out = tmp_path / 'out'
    monkeypatch.setattr(sys, 'argv', ['gstripe', 'missing', str(out), option])
    with pytest.raises(SystemExit) as exc:
        gstripe.main()
    assert exc.value.code == 2
    assert option.split('=')[0][2:].replace('-', '_') in capsys.readouterr().err.split('error:')[-1]
    assert not out.exists()


def test_refilter_cli_rejects_nan(monkeypatch, tmp_path, capsys):
    out = tmp_path / 'selected.tsv'
    monkeypatch.setattr(sys, 'argv', ['refilter', 'missing', str(out), '--min_cross_score=nan'])
    with pytest.raises(SystemExit) as exc:
        evidence.main()
    assert exc.value.code == 2 and 'min_cross_score' in capsys.readouterr().err
    assert not out.exists()


def test_retired_options_are_absent(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['gstripe', '--help'])
    with pytest.raises(SystemExit) as exc:
        gstripe.main()
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    settings = asdict(GraphStripeCaller())
    for name in ('max_workers', 'force_multiprocessing', 'max_stripe_width'):
        assert name not in help_text and name not in settings
        with pytest.raises(TypeError):
            GraphStripeCaller(**{name: 1})
    # The former seventh positional argument was the inactive width.
    with pytest.raises(TypeError):
        GraphStripeCaller(False, -1, -1, 5000, 5000, 15000, 40000)
