"""Merge geometry and exact grouping independently of BEDPE binning and scoring."""
from itertools import combinations
from random import Random
from types import SimpleNamespace

import pytest

from gstripe.gstripe import GraphStripeCaller
from gstripe.merging import exact_groups


def stripe(i, start, end, partners=(1, 2), far=400_000):
    leaves = [SimpleNamespace(index=v) for v in partners]
    return SimpleNamespace(id=i, anchor_start=start, anchor_end=end, start=start, end=far,
                           length=far-start, direction='R', graph=None, _reference=None,
                           loop_clusters=[SimpleNamespace(leafs=leaves)])


def partition(rows, **kwargs):
    params = dict(max_gap=10_000, max_width=80_000, max_length_diff=200_000,
                  min_overlap=.25, cutoff=.5)
    groups = exact_groups(rows, **{**params, **kwargs})
    return tuple(sorted(tuple(sorted(s.id for s in g)) for g in groups))


@pytest.mark.parametrize('gap, merged', [(-5000, True), (0, True), (10000, True), (10001, False)])
def test_gap_measured_edge_to_edge(gap, merged):
    a = stripe(1, 0, 20_000)
    b = stripe(2, 20_000+gap, 50_000+gap)
    assert (partition([b, a]) == ((1, 2),)) == merged


def test_consecutive_gap_uses_only_members_and_all_pairs_use_other_limits():
    # Middle anchor has the highest ID and both of its gaps are exactly 10 kb.
    a, b, c = stripe(1, 0, 20_000), stripe(3, 30_000, 50_000), stripe(2, 60_000, 80_000)
    rows = [c, a, b]
    assert partition(rows) == ((1, 2, 3),)
    assert partition([a, c]) == ((1,), (2,))
    assert len(partition(rows, max_width=79_999)) == 2
    assert len(partition(rows, max_length_diff=59_999)) == 2
    assert len(partition(rows, min_overlap=.90)) == 2
    assert len(partition(rows, max_gap=9_999)) == 3
    assert partition([stripe(7, 0, 110_000)]) == ((7,),)


def test_body_excludes_anchor_and_uses_longer_body():
    a = stripe(1, 0, 10_000, far=110_000)
    b = stripe(2, 20_000, 30_000, far=55_000)
    assert partition([a, b]) == ((1, 2),)
    assert len(partition([a, b], min_overlap=.25001)) == 2
    assert len(partition([stripe(1, 0, 10_000, far=30_000), b], min_overlap=0)) == 2


def test_distal_jaccard_counts_unique_vertices_and_breaks_zero_gain_ties():
    a = stripe(1, 0, 10_000, [1, 1, 2, 3])
    b = stripe(2, 10_000, 20_000, [2, 1, 1, 4])
    assert partition([a, b]) == ((1,), (2,))  # 2/4 gives zero gain
    assert partition([a, b], cutoff=.49) == ((1, 2),)
    c = stripe(3, 20_000, 30_000, [1, 2, 4])
    assert partition([b, c, a]) == ((1,), (2, 3))
    assert partition([b, c, a], cutoff=.49) == ((1, 2, 3),)


def test_joint_optimum_beats_strongest_pair_and_ties_are_stable():
    # Adjacent similarities .8, 1, .8. Two .3 gains beat one .5 gain.
    sets = [range(4), range(5), range(5), range(1, 5)]
    rows = [stripe(i, i*20_000, i*20_000+10_000, s) for i, s in enumerate(sets)]
    assert partition(rows, max_width=30_000) == ((0, 1), (2, 3))
    assert partition(rows, max_width=30_000, cutoff=.65) == ((0,), (1, 2), (3,))
    tied = [stripe(i, i*20_000, i*20_000+10_000) for i in range(3)]
    assert partition(tied, max_width=30_000) == ((0,), (1, 2))
    assert partition(tied[::-1], max_width=30_000) == ((0,), (1, 2))


def test_weak_pair_can_contribute_to_optimal_triple():
    rows = [stripe(1, 0, 10_000, [1, 2]), stripe(2, 20_000, 30_000, [2, 3]),
            stripe(3, 40_000, 50_000, [1, 2, 3])]
    assert partition(rows[:2], cutoff=.45) == ((1,), (2,))
    assert partition(rows, cutoff=.45) == ((1, 2, 3),)


def test_skipped_stripe_can_be_left_separate_and_long_chains_do_not_recurse():
    rows = [stripe(1, 0, 10_000), stripe(2, 10_000, 20_000, [9, 10]), stripe(3, 20_000, 30_000)]
    assert partition(rows) == ((1, 3), (2,))
    long_chain = [stripe(i, 20_000*i, 20_000*i+10_000, far=20_000*i+250_000)
                  for i in range(1200)]
    assert len(partition(long_chain, max_width=30_000)) == 600


def test_exact_solver_against_exhaustive_partitions():
    # Generate every set partition independently, including noncontiguous groups.
    def partitions(ids):
        if not ids:
            yield ()
            return
        i, *tail = ids
        for parts in partitions(tail):
            yield ((i,),) + parts
            for j, part in enumerate(parts):
                yield ((i,) + part,) + parts[:j] + parts[j+1:]

    rng = Random(53)
    for _ in range(30):
        ids = list(range(6))
        rng.shuffle(ids)
        pos = {i: k*10_000 for k, i in enumerate(ids)}
        partners = {i: set(rng.sample(range(5), rng.randint(2, 5))) for i in ids}
        rows = [stripe(i, pos[i], pos[i]+8000, partners[i]) for i in ids]
        possible = []
        for parts in partitions(sorted(ids)):
            if any(max(pos[i] for i in g)-min(pos[i] for i in g) > 40_000 for g in parts):
                continue
            gain = sum(len(partners[i] & partners[j]) / len(partners[i] | partners[j]) - .5
                       for g in parts for i, j in combinations(g, 2))
            possible.append((-round(gain, 12), -len(parts), parts))
        assert partition(rows, max_gap=50_000, max_width=48_000) == min(possible)[2]


@pytest.mark.parametrize('kwargs', [
    dict(merge_method="unknown"), dict(merge_similarity_cutoff=1.1),
    dict(min_merge_body_overlap=-.01), dict(max_merge_gap=-1), dict(merge_stripes_threshold=1)
])
def test_bad_options(kwargs):
    with pytest.raises(ValueError):
        GraphStripeCaller(**kwargs).refine_stripes([])


def test_rejected_subset_can_still_form_valid_triple():
    rows = [stripe(i, i*20_000, i*20_000+10_000) for i in range(3)]
    groups = list(exact_groups(rows, max_gap=10_000, max_width=80_000, max_length_diff=200_000,
                               min_overlap=.25, cutoff=.5, accept=lambda group: len(group) == 3))
    assert groups == [tuple(rows)]


def test_invalid_orientation():
    with pytest.raises(ValueError, match="merge_orientation"):
        GraphStripeCaller(merge_orientation="all").refine_stripes([])
