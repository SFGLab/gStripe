"""Coordinate conversion, origin-zero binning and overlap-only graph construction."""
import json

import pandas as pd
import pytest

from gstripe.genomic_tools import normalize_contacts
from gstripe.gstripe import GraphStripeCaller


BEDPE = dict(input_zero_based=True, input_half_open=True)
COLS = 'chromosome_A start_A end_A chromosome_B start_B end_B petcount'.split()


def frame(*intervals):
    return pd.DataFrame([('chr1', a, b, 'chr1', 80000, 85000, 1)
                         for a, b in intervals], columns=COLS)


@pytest.mark.parametrize('kwargs,first,second', [
    ({}, (1, 5000), (5001, 10000)),
    ({'input_zero_based': True}, (0, 4999), (5000, 9999)),
    ({'input_half_open': True}, (1, 5001), (5001, 10001)),
    (BEDPE, (0, 5000), (5000, 10000)),
    ({'fix_bin_start': True}, (0, 5000), (5000, 10000)),
])
def test_input_conventions_before_binning(kwargs, first, second):
    data = pd.DataFrame([('chr1', *first, 'chr1', *second, 7)], columns=COLS)
    original = data.copy()
    for size in (1, 5000):
        c = GraphStripeCaller(**kwargs, data_bin_size=size)
        assert c.prepare_interactions(data)[COLS].iloc[0].tolist() == [
            'chr1', 0, 5000, 'chr1', 5000, 10000, 7]
        pd.testing.assert_frame_equal(data, original)
        if c.fix_bin_start:
            assert c.input_zero_based and c.input_half_open


def test_outward_binning_preserves_complete_spans():
    data = frame((0, 1), (4999, 5000), (4999, 5001), (5000, 5001),
                 (5000, 30000), (6974459, 6975001))
    # Keep the distal anchor to the right in every row.
    data[['start_B', 'end_B']] = [8000000, 8005000]
    binned = GraphStripeCaller(**BEDPE).prepare_interactions(data)
    assert binned[['start_A', 'end_A']].values.tolist() == [
        [0, 5000], [0, 5000], [0, 10000], [5000, 10000], [5000, 30000], [6970000, 6980000]]
    anchors, _ = normalize_contacts(binned)
    assert (anchors.length == anchors.end - anchors.start).all()


@pytest.mark.parametrize('zero,base', [(False, 1), (True, 0)])
def test_inclusive_single_base(zero, base):
    caller = GraphStripeCaller(input_zero_based=zero, data_bin_size=1)
    result = caller.prepare_interactions(frame((base, base)))
    assert result.loc[0, ['start_A', 'end_A']].tolist() == [0, 1]


@pytest.mark.parametrize('kwargs,interval', [
    ({}, (0, 5000)), ({}, (-1, 1)), (BEDPE, (-1, 0)),
    (BEDPE, (5, 5)), ({'input_half_open': True}, (1, 1)), ({}, (3, 2)),
])
def test_reject_invalid_anchors(kwargs, interval):
    with pytest.raises(ValueError, match='Invalid anchor A at input index 0'):
        GraphStripeCaller(**kwargs).prepare_interactions(frame(interval))


@pytest.mark.parametrize('size', [0, -1, 1.5])
def test_reject_invalid_bin_size(size):
    with pytest.raises(ValueError, match='data_bin_size'):
        GraphStripeCaller(data_bin_size=size).prepare_interactions(frame((1, 10)))


def test_one_base_overlap_chains_but_touching_stays_separate():
    caller = GraphStripeCaller(data_bin_size=1, **BEDPE)
    df = frame((0, 5), (4, 8), (7, 9), (9, 10))
    graph = caller.create_graphs(caller.prepare_interactions(df))['chr1']
    assert list(zip(graph.vs['start'], graph.vs['end'])) == [(0, 9), (9, 10), (80000, 85000)]
    assert graph.es['n_contacts'] == [3, 1]


def test_binned_graph_support_and_removed_rows(tmp_path):
    source = tmp_path / 'contacts.bedpe'
    source.write_text('chr1 5001 10000 chr1 1 5000 2\n'
                      'chr1 1 5000 chr2 5001 10000 4\n'
                      'chr1 1 5000 chr1 5001 10000 3\n'
                      'chr1 1 1 chr1 4000 4001 9\n')
    caller = GraphStripeCaller()
    contacts = caller._read_contacts(source)
    graph = caller.create_graphs(caller.prepare_interactions(contacts))['chr1']
    assert graph.es['weight'] == [5]
    assert graph.es['source_row'] == [(0, 2)]
    assert graph.vs['max_length'] == [5000, 5000]
    caller.candidate_pipeline(source, evidence_dir=tmp_path)
    run = json.loads((tmp_path / 'run.json').read_text())
    assert run['graph_counts'] == dict(cis_contacts=3, unique_anchors=2, vertices=2,
                                       edges=1, collapsed_contacts=1, self_loop_contacts=1)
    assert not run['caller']['input_zero_based'] and not run['caller']['input_half_open']
    assert pd.read_table(tmp_path / 'interactions.tsv').start_A.tolist() == [1, 1, 1]
    assert set(pd.read_table(tmp_path / 'support.tsv').source_row) == {0, 2}


def test_file_and_dataframe_match_after_conversion(tmp_path):
    source = tmp_path / 'contacts.bedpe'
    rows = [('chr1', 1, 5000, 'chr1', start + 1, start + 5000, 1)
            for start in [40000, 80000, 120000]]
    df = pd.DataFrame(rows, columns=COLS)
    df.to_csv(source, sep='\t', header=False, index=False)
    caller = GraphStripeCaller()
    a = caller.get_stripes_dataframe(caller.candidate_pipeline(source))
    df[['start_A', 'start_B']] -= 1
    b = caller.get_stripes_dataframe(GraphStripeCaller(**BEDPE).candidate_pipeline(df))
    pd.testing.assert_frame_equal(a, b)
    assert a[['anchor_start', 'anchor_end', 'start', 'end']].values.tolist() == [[0, 5000, 0, 125000]]
