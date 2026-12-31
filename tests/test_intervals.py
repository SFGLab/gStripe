import numpy as np
import pandas as pd
import pytest

from gstripe.genomic_tools import normalize_contacts
from gstripe.graphs import ClusterOverlappingAnchors, CreateGraph


def test_clusters_follow_sorted_anchors_and_running_end():
    anchors = pd.DataFrame(
        [('b', 0, 7), ('a', 2, 4), ('a', 9, 14), ('a', 0, 10),
         ('a', 14, 17), ('a', 14, 17), ('a', 18, 19)],
        columns=['chromosome', 'start', 'end'],
    )
    ordered, ids = ClusterOverlappingAnchors()(anchors)
    assert ordered.index.tolist() == [3, 1, 2, 4, 5, 6, 0]
    np.testing.assert_array_equal(ids, [0, 0, 0, 1, 1, 2, 3])
    _, expanded = ClusterOverlappingAnchors(expand_by=1)(anchors)
    np.testing.assert_array_equal(expanded, [0, 0, 0, 0, 0, 0, 1])


def test_midpoint_expansion_and_chromosome_boundaries():
    anchors = pd.DataFrame({'chromosome': ['a', 'b', 'a', 'a'], 'midpoint': [8, 8, 8, 12]})
    for width, expected in [(0, [0, 1, 2, 3]), (2, [0, 0, 1, 2]), (3, [0, 0, 0, 1])]:
        _, ids = ClusterOverlappingAnchors(width, expand_from_midpoint=True)(anchors)
        np.testing.assert_array_equal(ids, expected)


def test_empty_and_invalid_intervals():
    anchors = pd.DataFrame(columns=['chromosome', 'start', 'end'])
    _, ids = ClusterOverlappingAnchors()(anchors)
    assert ids.size == 0 and ids.dtype.kind == 'i'
    invalid = pd.DataFrame([('chr22', 15, 10)], columns=anchors.columns)
    with pytest.raises(ValueError):
        ClusterOverlappingAnchors(expand_by=10)(invalid)


def test_overlapping_pairs():
    from gstripe.ranges import overlapping_pairs
    a = np.array([1, 2, 8])
    b = np.array([3, 5, 9])
    pairs = overlapping_pairs(a, np.array([5,4,9]), b, np.array([6,8,10]))
    assert pairs.tolist() == [[0,0],[1,0]]


def test_merged_node_midpoints_and_graph_weights():
    pytest.importorskip('igraph')
    loops = pd.DataFrame(
        [('x', 4, 6, 'x', 15, 18, 3), ('x', 5, 9, 'x', 15, 18, 4)],
        columns='chromosome_A start_A end_A chromosome_B start_B end_B petcount'.split(),
    )
    graph, _, _ = CreateGraph()(*normalize_contacts(loops))
    assert graph.vs['midpoint'] == [6, 16]
    assert graph.es['weight'] == [7.0]
