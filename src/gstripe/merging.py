"""Exact partitioning of trimmed, structurally eligible stripes.

Geometry and structural eligibility restrict the available groups. Only the
Jaccard similarity of distinct retained distal vertices enters the objective.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Iterable, Iterator

if TYPE_CHECKING:
    from .gstripe import Stripe


def _blocks(stripes, max_gap):
    """Split at gaps no subset of anchors could bridge, even with nested anchors."""
    block = []
    end = 0
    for stripe in stripes:
        if block and stripe.anchor_start - end > max_gap:
            yield block
            block = []
        end = max(end, stripe.anchor_end) if block else stripe.anchor_end
        block.append(stripe)
    if block:
        yield block


def _body(stripe):
    if stripe.direction == 'R':
        return stripe.anchor_end, stripe.end
    return stripe.start, stripe.anchor_start


def _options(block, max_gap, max_width, max_length_diff, min_overlap, cutoff, accept):
    """List feasible, positive-gain groups by smallest member ID, plus singletons."""
    options = {s.id: [((s.id,), 0.)] for s in block}
    if len(options) != len(block):
        raise ValueError('Stripe IDs must be unique within a merge block')
    partners = [{v.index for cluster in s.loop_clusters for v in cluster.leafs} for s in block]
    bodies = [_body(s) for s in block]
    gains = {}
    for i, a in enumerate(block):
        x1, x2 = bodies[i]
        for j in range(i + 1, len(block)):
            b = block[j]
            if b.anchor_start - a.anchor_start > max_width:
                break
            if max(a.anchor_end, b.anchor_end) - a.anchor_start > max_width:
                continue
            if a.graph is not b.graph or a._reference is not b._reference:
                continue
            if abs(a.length - b.length) > max_length_diff:
                continue
            y1, y2 = bodies[j]
            overlap = min(x2, y2) - max(x1, y1)
            if overlap <= 0 or overlap / max(x2 - x1, y2 - y1) < min_overlap:
                continue
            shared = len(partners[i] & partners[j])
            union = len(partners[i]) + len(partners[j]) - shared
            gains[i, j] = (shared / union if union else 0.) - cutoff

    # Extend in genomic order. Only the last member's gap to the new anchor
    # matters, but every earlier member must satisfy the other constraints.
    for i in range(len(block)):
        pending = [((i,), 0.)]
        while pending:
            group, gain = pending.pop()
            last = group[-1]
            for j in range(last + 1, len(block)):
                if block[j].anchor_start - block[last].anchor_end > max_gap:
                    break
                if block[j].anchor_start - block[i].anchor_start > max_width:
                    break
                if not all((k, j) in gains for k in group):
                    continue
                extended = group + (j,)
                value = gain + sum(gains[k, j] for k in group)
                # A nonpositive group loses to its singletons, but extending
                # that same group can still improve the objective.
                pending.append((extended, value))
                if value > 0:
                    # A failing subset may still be part of a feasible larger group.
                    if accept is not None and not accept(tuple(block[k] for k in extended)):
                        continue
                    ids = tuple(sorted(block[k].id for k in extended))
                    options[ids[0]].append((ids, value))
    return options


def _partition(options):
    """Choose disjoint groups exactly, with no recursion along the chromosome.

    At each ID, the state is the set of later IDs already taken by earlier
    groups. Equivalent states share a single suffix problem. The number of
    states can grow exponentially with local density inside the span limit.
    """
    empty = frozenset()
    states = {empty}
    layers = []
    for i in sorted(options):
        layer = {}
        for taken in states:
            if i in taken:
                layer[taken] = [((), 0., taken - {i})]
            else:
                layer[taken] = [(ids, gain, taken.union(ids[1:]))
                                for ids, gain in options[i] if taken.isdisjoint(ids)]
        layers.append(layer)
        states = {after for choices in layer.values() for _, _, after in choices}

    # Maximize total gain. At a tie prefer more separate groups, then the
    # lexicographically smallest sorted member IDs, as in the merge lab.
    scores = {empty: (0., 0)}
    path = []
    while layers:
        previous, step = {}, {}
        for taken, choices in layers.pop().items():
            best = None
            for ids, gain, after in choices:
                suffix, count = scores[after]
                total = gain + suffix
                count += bool(ids)
                key = (-round(total, 12), -count, ids)
                if best is None or key < best:
                    best = key
                    previous[taken] = (total, count)
                    step[taken] = (ids, after)
        scores = previous
        path.append(step)
    taken = empty
    for step in reversed(path):
        ids, taken = step[taken]
        if ids:
            yield ids


def exact_groups(stripes: Iterable[Stripe], *, max_gap: int, max_width: int,
                 max_length_diff: int, min_overlap: float, cutoff: float,
                 accept=None) -> Iterator[tuple[Stripe, ...]]:
    """Yield groups in genomic order for a single chromosome and direction."""
    ordered = sorted(stripes, key=lambda s: (s.anchor_start, s.id))
    for block in _blocks(ordered, max_gap):
        if len(block) == 1:
            yield (block[0],)
            continue
        options = _options(block, max_gap, max_width, max_length_diff, min_overlap, cutoff, accept)
        membership = {i: ids for ids in _partition(options) for i in ids}
        groups = {}
        for stripe in block:
            groups.setdefault(membership[stripe.id], []).append(stripe)
        for group in groups.values():
            yield tuple(group)
