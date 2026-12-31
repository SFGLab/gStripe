"""Initial fan groups use both interval boundaries and a strand-relative scan."""
import json
import subprocess
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from gstripe.gstripe import GraphStripeCaller, StripeDirection

LIMIT = 200_000
BEDPE = dict(input_zero_based=True, input_half_open=True)


def partition(intervals, mirror, **kwargs):
    caller = GraphStripeCaller(**kwargs)
    fans = []
    for i, (start, end) in enumerate(intervals):
        if mirror:
            start, end = LIMIT - end, LIMIT - start
        fans.append(SimpleNamespace(anchor_start=start, anchor_end=end, chromosome='chr1', index=i,
                                    direction=StripeDirection.left if mirror else StripeDirection.right))
    # Supply genomic order as in extraction, including on the reflected map.
    groups = caller.cluster_fans(sorted(fans, key=lambda f: f.anchor_start))
    return [[f.index for f in group] for group in groups]


@pytest.mark.parametrize('mirror', [False, True])
def test_bounded_consecutive_gaps(mirror):
    # Both limits are inclusive. The third anchor is 10 kb from the first one's end.
    spans = [(0, 5000), (10000, 12000), (15000, 20000), (20000, 25000)]
    assert partition(spans, mirror) == [[0, 1, 2], [3]]
    assert partition(spans[:2], mirror, max_fan_cluster_gap=4999) == [[0], [1]]
    assert partition(spans[:3], mirror, max_fan_cluster_span=19999) == [[0, 1], [2]]
    # A thin pair fits the span but exceeds the gap by one bp.
    assert partition([(0, 1000), (6001, 7000)], mirror) == [[0], [1]]
    # A single graph vertex can exceed the cap. Never split or discard it.
    assert partition([(0, 25000), (25000, 30000)], mirror) == [[0], [1]]
    assert partition([(i, i+5000) for i in range(0, 45000, 5000)], mirror) == [
        [0, 1, 2, 3], [4, 5, 6, 7], [8]]


@pytest.mark.parametrize('mirror', [False, True])
def test_zero_gap_and_zero_span(mirror):
    spans = [(0, 5000), (0, 5000), (5000, 10000), (10001, 15000)]
    assert partition(spans, mirror, max_fan_cluster_gap=0) == [[0, 1, 2], [3]]
    for gap in (0, 5000):
        assert partition(spans, mirror, max_fan_cluster_span=0, max_fan_cluster_gap=gap) == [[0, 1], [2], [3]]


@pytest.mark.parametrize('name', ['max_fan_cluster_gap', 'max_fan_cluster_span'])
@pytest.mark.parametrize('bad', [-1, 1.5, True])
def test_invalid_fan_settings(name, bad):
    with pytest.raises(ValueError, match=name):
        GraphStripeCaller(**{name: bad})


def example(mirror):
    rows = []
    for a, b in [(0, 100000), (0, 150000), (10000, 100000), (20000, 100000)]:
        if mirror:
            a, b = LIMIT-b-5000, LIMIT-a-5000
        rows.append(('chr1', a, a+5000, 'chr1', b, b+5000))
    return pd.DataFrame(rows, columns='chromosome_A start_A end_A chromosome_B start_B end_B'.split())


def test_mirrored_fan_chain_preserves_filtered_geometry_and_scores():
    def run(mirror):
        c = GraphStripeCaller(**BEDPE)
        calls = c.full_pipeline(example(mirror))
        assert len(calls) == 2  # Historically two calls on the original and one after reflection.
        result = c.get_stripes_dataframe(calls).reset_index().drop(columns='stripe_id')
        if mirror:
            result.direction = result.direction.map({'L':'R', 'R':'L'})
            for a, b in [('start','end'), ('anchor_start','anchor_end')]:
                result[a], result[b] = LIMIT-result[b], LIMIT-result[a]
        return result.set_index('direction').sort_index()
    pd.testing.assert_frame_equal(run(False), run(True), check_exact=True)


def test_cli_zero_limits_preserve_coincident_contacts_and_reference_settings(tmp_path):
    source = tmp_path/'fans.bedpe'
    # Two contacts from one anchor and a third from a distinct, touching anchor.
    source.write_text('chr1 0 5000 chr1 60000 65000\nchr1 0 5000 chr1 90000 95000\n'
                      'chr1 5000 10000 chr1 60000 65000\n')
    ref = tmp_path/'gap.json'
    subprocess.run([sys.executable, '-m', 'gstripe.gstripe', str(source), str(tmp_path),
                    '--name', 'run', '--quiet', '--evidence', '--input-zero-based', '--input-half-open',
                    '--max-fan-cluster-span', '0', '--max_fan_cluster_gap', '0',
                    '--save-gap-reference', str(ref)], check=True)
    raw = pd.read_table(tmp_path/'run.evidence/raw.tsv')
    right = raw[raw.direction == 'R']
    assert right.n_fans.tolist() == [1, 1]
    assert right.n_edges.tolist() == [2, 1]
    payload = json.loads(ref.read_text())
    assert payload['settings']['max_fan_cluster_span'] == payload['settings']['max_fan_cluster_gap'] == 0
    # A positional-gap reference from the previous release has no outer span.
    del payload['settings']['max_fan_cluster_span']
    ref.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match='Incompatible gap reference'):
        GraphStripeCaller(**BEDPE, max_fan_cluster_gap=0, max_fan_cluster_span=0,
                          gap_reference=ref).raw_pipeline(source)
