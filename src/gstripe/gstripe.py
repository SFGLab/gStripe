#!/usr/bin/env python

from __future__ import annotations

import argparse
import csv
import itertools
import math
import operator
import os
import re
import sys
import logging
from dataclasses import InitVar, KW_ONLY, dataclass, fields
from enum import Enum
from functools import reduce
from operator import itemgetter
from typing import List, Iterable, Tuple, Dict, Any, Union, Optional

import igraph as ig
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from numpy.random import default_rng

from .ranges import RangeSeries
from .graphs import CreateGraph, ClusterOverlappingAnchors
from .merging import exact_groups
from .scoring import (CROSS_AGGREGATIONS, CROSS_FLOOR, CROSS_LOCAL_METHODS, GapReference,
                      GapSettings, aggregate_cross_score, cumulative_stripe_scores, local_continuity,
                      WEIGHT_MODES, interaction_weights, validate_cutoffs, validate_score)
from .task import Timer, Task, MessagePrinter
from .utils import from_argparse_args, LOG_LEVELS
from .genomic_tools import (convert_contact_coordinates, normalize_contacts, order_contacts,
                            read_raw_contacts_from_bedpe)
from .evidence import (
    DEFAULT_MIN_CROSS_SCORE, DEFAULT_MIN_STRIPE_SCORE, FEATURES, add_score_arguments, save_evidence,
)

rng = default_rng()


def setup_logger(logger, log_file=None, file_level=logging.DEBUG, console_level=logging.INFO):
    # log_levels = logging.getLevelNamesMapping()  # needs Python 3.11...
    if isinstance(file_level, str):
        file_level = LOG_LEVELS[file_level.upper()]
    if isinstance(console_level, str):
        console_level = LOG_LEVELS[console_level.upper()]

    log_format = logging.Formatter(
        '[%(levelname)s] %(message)s'
    )

    console_handler = logging.StreamHandler()
    console_handler.setLevel(console_level)
    console_handler.setFormatter(log_format)
    logger.addHandler(console_handler)
    level = console_level

    if log_file:
        file_handler = logging.FileHandler(log_file, mode='w')
        file_handler.setLevel(file_level)
        file_handler.setFormatter(log_format)
        logger.addHandler(file_handler)
        level = min(level, file_level)

    logger.setLevel(level)    


class Attrs(Enum):
    """
    Helper class for getting attribute values from an igraph.Graph vertices or edges.
    """
    # VERTEX ATTRS
    CHROMOSOME = 'chromosome'
    ANCHOR_START = 'start'
    ANCHOR_END = 'end'
    NODE_ID = 'node_id'
    # EDGE ATTRS
    WEIGHT = 'total_petcount'
    LENGTH = 'max_length'  # TODO: remove
    LOOP_COUNT = 'n_contacts'
    EDGE_ID = 'edge_id'

    def get(self, entity):
        """
        Get the attribute value for a single vertex or edge.

        Args:
            entity: vertex or edge of an igraph.Graph

        Returns:
            The attribute value.
        """
        return entity[self.value]

    def get_all(self, entities_iterable):
        """
        Iterate over the attribute value for an iterable of vertices or edges.

        Args:
            entities_iterable: Iterable of vertics or edges of an igraph.Graph

        Returns:
            An iterator over the values of the attribute for the provided input iterable.
        """
        return (self.get(entity) for entity in entities_iterable)


def create_chromosome_graphs(bedpe_df: pd.DataFrame) -> Iterable[Tuple[str, ig.Graph]]:
    """
    Create graph representation of each chromosome in input interaction dataframe.

    Args:
        bedpe_df: Prepared cis interactions with zero-based half-open anchors.
    
    Returns:
        Yields tuples of the form (chromosome_name, graph)
    """
    aggregation = {}
    if 'source_row' in bedpe_df:
        aggregation['source_row'] = tuple
    if 'interaction_weight' in bedpe_df:
        aggregation['interaction_weight_sum'] = pd.NamedAgg(column='interaction_weight', aggfunc='sum')
    graph_creator = CreateGraph(
        add_strand_edges=None,
        anchor_clustering=ClusterOverlappingAnchors(),
        contacts_data_aggregation=aggregation,
        remove_loops=True
    )
    for raw_label, chrom_df in bedpe_df.groupby('chromosome_A', observed=True):
        anchors, contacts = normalize_contacts(chrom_df)
        graph, *_ = graph_creator(anchors, contacts)
        graph['unique_anchors'] = len(anchors)
        graph['cis_contacts'] = len(contacts)
        yield raw_label, graph


def vertices_sorted_by_attribute(vertices, attr, reverse=False):
    """
    Get igraph vertices sorted by arttribute value.
    """
    if isinstance(attr, Attrs):  # TODO: move to graphs, not only vertices
        attr = attr.value
    return sorted(vertices, key=lambda v: v[attr], reverse=reverse)


class StripeDirection(Enum):
    """
    Represents the direction of the stripe: R or L.
    """
    right = ('R', True, operator.le, 'horizontal') # equal values should not happen, but will be put in 'R'
    left = ('L', False, operator.gt, 'vertical')

    def __init__(self, code, is_increasing, compare_op, alias):
        self.code = code
        self.is_increasing = is_increasing  # position_increases_with_length
        self.compare_op = compare_op  # anchor_to_leafs_relation
        self.alias = alias

    def __str__(self):
        return self.code

    def __eq__(self, other):
        if isinstance(other, StripeDirection):
            return self.code == other.code
        elif isinstance(other, str):
            return self.code == other
        else:
            return False

    def __hash__(self):
        return hash(self.code)

    def sort(self, collection, key=lambda x: x):
        lst = list(collection)
        lst.sort(key=key, reverse=not self.is_increasing)
        return lst

    def sort_vertices(self, collection):
        attr = Attrs.ANCHOR_START if self.is_increasing else Attrs.ANCHOR_END
        return self.sort(collection, key=lambda v: attr.get(v))


class Fan(object):
    def __init__(self, graph: ig.Graph, direction: StripeDirection, anchor: ig.Vertex, leafs: Iterable[ig.Vertex]):
        if graph is None or anchor is None:
            raise ValueError("Must provide graph and anchor")
        self.graph = graph        
        self.anchor = anchor
        leafs = direction.sort_vertices(leafs)
        if len(leafs) < 1:
            raise ValueError("Must provide at least one leaf")
        self.leafs = leafs
        self.edge_ids = [graph.get_eid(anchor, v) for v in self.leafs]
        self.edges = [graph.es[eid] for eid in self.edge_ids]
        self.chromosome = Attrs.CHROMOSOME.get(self.anchor)
        self.anchor_start = Attrs.ANCHOR_START.get(self.anchor)
        self.anchor_end = Attrs.ANCHOR_END.get(self.anchor)
        self.leafs_start = min(Attrs.ANCHOR_START.get_all(self.leafs))
        self.leafs_end = max(Attrs.ANCHOR_END.get_all(self.leafs))
        self.direction = direction
        pos_attr = Attrs.ANCHOR_START if direction.is_increasing else Attrs.ANCHOR_END
        self.positions = list(pos_attr.get_all(self.leafs))

    def __len__(self):
        return len(self.leafs)

    def __hash__(self):
        return hash((self.direction, Attrs.NODE_ID.get(self.anchor)))

    def __repr__(self):
        return f"<{self.direction}|{len(self)}|{self.anchor_start}-{self.anchor_end}|{self.leafs_start}-{self.leafs_end}>"


class LoopCluster(object):
    def __init__(self, leafs, edges, edge_ids, fans_by_leaf):
        self.leafs = list(leafs)
        self.edges = list(edges)
        self.edge_ids = list(edge_ids)
        # One (raw opposite stripe, raw cluster index) per retained graph edge.
        self.edge_partners = ()
        self.unique_leafs = get_unique_vertices(self.leafs)
        self.fans_by_leaf = list(fans_by_leaf)
        self.fans = set(self.fans_by_leaf)
        fs = min(f.anchor_start for f in self.fans)
        fe = max(f.anchor_end for f in self.fans)
        ls = min(Attrs.ANCHOR_START.get_all(self.leafs))
        le = max(Attrs.ANCHOR_END.get_all(self.leafs))
        self.anchor_start = fs
        self.anchor_end = fe
        self.leafs_start = ls
        self.leafs_end = le
        if fs <= ls:
            self.left_start = fs
            self.left_end = fe
            self.right_start = ls
            self.right_end = le
        else:
            self.left_start = ls
            self.left_end = le
            self.right_start = fs
            self.right_end = fe
        self.length = self.leafs_end - self.leafs_start
        self.width = self.anchor_end - self.anchor_start

    def __len__(self):
        return len(self.edges)

    @classmethod
    def from_blade_cluster(cls, blade_cluster):
        vertices = []
        edges = []
        edge_ids = []
        fans_by_leaf = []
        for _, v, e, eid, fan in blade_cluster:
            vertices.append(v)
            edges.append(e)
            edge_ids.append(eid)
            fans_by_leaf.append(fan)
        return LoopCluster(vertices, edges, edge_ids, fans_by_leaf)


def get_unique_vertices(vertices, id_attr=Attrs.NODE_ID):
    ids = set()
    unique_verts = []
    for v in vertices:
        _id = id_attr.get(v)
        if _id not in ids:
            unique_verts.append(v)
            ids.add(_id)
    return unique_verts


@dataclass(frozen=True)
class _ScoreReference:
    """Run-specific settings and one frozen gap distribution for raw and derived stripes."""
    gaps: GapReference
    exponent: float
    first_cluster_weight: float
    all_partners: bool
    cross_local_method: str
    cross_aggregation: str
    weighted: bool


class Stripe(object):
    def __init__(
        self,
        graph: ig.Graph,
        loop_clusters: Iterable[LoopCluster],
        stripe_id: int = -1
    ):
        assert graph is not None
        self._id = stripe_id
        self.member_ids = (stripe_id,)
        self.graph = graph
        self.loop_clusters = list(loop_clusters)
        self.orthogonal_stripes = [(None, -1) for _ in range(len(self.loop_clusters))]
        assert len(self.loop_clusters) > 0
        self.fans = sorted(set(f for lc in self.loop_clusters for f in lc.fans), key=lambda f: f.anchor_start)
        assert len(self.fans) > 0
        self.direction = self.fans[0].direction
        assert all(f.direction == self.direction for f in self.fans)
        self.chromosome = self.fans[0].chromosome
        assert all(f.chromosome == self.chromosome for f in self.fans)

        # width (always increasing)
        self.anchor_start = min(f.anchor_start for f in self.fans)
        self.anchor_end = max(f.anchor_end for f in self.fans)
        self.position = (self.anchor_start + self.anchor_end) // 2

        # leaf segment extents (in order from anchor to end of stripe)
        l_min = min(lc.leafs_start for lc in self.loop_clusters)
        l_max = max(lc.leafs_end for lc in self.loop_clusters)
        if self.direction.is_increasing:  # R
            self.leafs_start = l_min
            self.leafs_end = l_max
        else:
            self.leafs_start = l_max
            self.leafs_end = l_min

        # length (always increasing)
        if self.direction.is_increasing:  # R
            self.start = self.anchor_start
            self.end = self.leafs_end
        else:  # L
            self.start = self.leafs_end
            self.end = self.anchor_end

        # features
        self.data_start = None
        self.data_end = None
        self.features = {}
        self._reference = None
        self.n_fans = len(self.fans)
        self.n_edges = sum(len(lc) for lc in self.loop_clusters)
        self.n_leafs = len(get_unique_vertices(v for cl in self.loop_clusters for v in cl.unique_leafs))

    @property
    def id(self):
        return self._id

    @property
    def length(self):
        return self.end - self.start

    @property
    def width(self):
        return self.anchor_end - self.anchor_start

    def __len__(self):
        return len(self.loop_clusters)

    def __repr__(self):
        return f"<{self.direction}-{self.id}|{self.n_fans}|{self.n_edges}|{self.anchor_start}-{self.anchor_end}|{self.start}-{self.end}>"

    def _measure(self, gap_floor_bp):
        """Measure full partial spans and uncovered gaps, starting at the facing anchor edge."""
        f = self.features
        lengths = f['length'] = np.empty(len(self), dtype=np.int64)
        gaps = f['gap_size'] = np.empty(len(self), dtype=np.int64)
        weights = f['weight'] = np.empty(len(self), dtype=float)
        counts = f['loop_count'] = np.empty(len(self), dtype=np.int64)
        orientation = f['orientation_score'] = np.empty(len(self), dtype=float)
        right = self.direction.is_increasing
        base = self.anchor_start if right else self.anchor_end
        prev = self.anchor_end if right else self.anchor_start
        for i, leaf in enumerate(self.loop_clusters):
            if right:
                lengths[i] = leaf.leafs_end - base
                gaps[i] = max(0, leaf.leafs_start - prev)
                prev = leaf.leafs_end
            else:
                lengths[i] = base - leaf.leafs_start
                gaps[i] = max(0, prev - leaf.leafs_end)
                prev = leaf.leafs_start
            weights[i] = sum(Attrs.WEIGHT.get_all(leaf.edges))
            counts[i] = sum(Attrs.LOOP_COUNT.get_all(leaf.edges))
            orientation[i] = leaf.length / leaf.width
        relative = np.maximum(gaps, gap_floor_bp) / np.maximum(lengths, gap_floor_bp)
        f['raw_gap_score'] = np.maximum(-np.log10(relative), 0.)

    def _score_intrinsic(self, reference):
        self._reference = reference
        f = self.features
        q = reference.gaps.percentile(f['raw_gap_score'])
        f['gap_score'] = q
        f['worst_gap_score'] = np.minimum.accumulate(q)
        if reference.weighted:
            # Pool source rows, so collapsing parallel edges and rebuilding groups
            # never changes their relative contribution within a cluster.
            totals = [math.fsum(e['interaction_weight_sum'] for e in cluster.edges)
                      for cluster in self.loop_clusters]
            f['interaction_weight'] = np.asarray(totals) / f['loop_count']
        else:
            f['interaction_weight'] = np.ones_like(q)
        f['stripe_score'] = cumulative_stripe_scores(
            q, reference.exponent, reference.first_cluster_weight,
            f['interaction_weight'] if reference.weighted else None)

    def scoring_partners(self, i):
        """Return each contributing raw position once, even across repeated edges."""
        leaf = self.loop_clusters[i]
        if self._reference.all_partners and len(leaf.edge_partners) > 1:
            return tuple(dict.fromkeys(leaf.edge_partners))
        return (self.orthogonal_stripes[i],)

    def partner_scores(self, i):
        for other, j in self.scoring_partners(i):
            if other is None or other._reference is not self._reference or not 0 <= j < len(other):
                raise ValueError(f'Invalid orthogonal partner for stripe {self.id}, leaf {i}')
            q = other.features['gap_score']
            value = q[j] if j + 1 == len(q) else local_continuity(
                q[j], q[j + 1], self._reference.cross_local_method, orthogonal=True)
            yield other, j, value

    def _score_cross(self):
        q = self.features['gap_score']
        along = self.features['l_score'] = q.copy()
        along[:-1] = local_continuity(q[:-1], q[1:], self._reference.cross_local_method)
        across = self.features['w_score'] = np.empty_like(q)
        for i in range(len(self)):
            scores = [value for _, _, value in self.partner_scores(i)]
            across[i] = math.fsum(scores) / len(scores)
        self.features['cross_score'] = along / np.maximum(across, CROSS_FLOOR)

    @property
    def aggregate_cross_score(self):
        """The stripe-level value used by both selection and table export."""
        return aggregate_cross_score(self.features, self._reference.cross_aggregation)

    def _derive(self, leaves, partners, stripe_id):
        derived = Stripe(self.graph, leaves, stripe_id)
        derived.orthogonal_stripes = partners
        if self._reference is not None:
            derived._measure(self._reference.gaps.settings.gap_floor_bp)
            derived._score_intrinsic(self._reference)
            derived._score_cross()
        return derived

    def trim(self, end: int):
        if not 0 < end <= len(self):
            raise ValueError('Expected a nonempty prefix of the stripe')
        result = self._derive(self.loop_clusters[:end], self.orthogonal_stripes[:end], self.id)
        result.member_ids = self.member_ids
        return result

    def merge(self, other: Stripe) -> Stripe:
        """Historical concatenation for legacy and exact-v1 replay."""
        if other is None:
            return self
        if other.anchor_start < self.anchor_start:
            return other.merge(self)
        if (self.graph is not other.graph or self.direction != other.direction
                or self.chromosome != other.chromosome or self._reference is not other._reference):
            raise ValueError('Cannot merge stripes from different graphs, directions or score references')
        # Preserve the original ordering and every cluster's raw partner.
        ordered = self.direction.sort(
            zip(self.loop_clusters + other.loop_clusters,
                self.orthogonal_stripes + other.orthogonal_stripes),
            key=lambda item: item[0].leafs_start
        )
        leaves, partners = zip(*ordered)
        result = self._derive(list(leaves), list(partners), min(self.id, other.id))
        result.member_ids = tuple(sorted(self.member_ids + other.member_ids))
        return result


def fans_in_graph(
        graph: ig.Graph,
        min_size=1,
        max_size=sys.maxsize - 1,
        position_attribute=Attrs.ANCHOR_START
) -> Tuple[List[Fan], List[Fan]]:
    assert min_size >= 1
    assert max_size >= min_size

    left_fans = []
    right_fans = []

    for anchor in vertices_sorted_by_attribute(graph.vs(), attr=position_attribute):
        left_leafs = []
        right_leafs = []
        is_left = StripeDirection.left.compare_op
        for v in anchor.neighbors():
            if is_left(position_attribute.get(anchor), position_attribute.get(v)):
                left_leafs.append(v)  # equal values should not happen, but will be put in 'R'
            else:
                right_leafs.append(v)
        if min_size <= len(left_leafs) <= max_size:
            left_fans.append(Fan(graph, StripeDirection.left, anchor, left_leafs))
        if min_size <= len(right_leafs) <= max_size:
            right_fans.append(Fan(graph, StripeDirection.right, anchor, right_leafs))

    return right_fans, left_fans


def cluster_sorted_objects_by_position(
        objects: List[Any],
        get_position=lambda o: o,
        max_span=0
) -> List[List[Any]]:
    cluster_list = []
    if len(objects) == 0:
        return cluster_list
    prev_start = objects[0]
    cluster = [prev_start]
    last_pos = get_position(prev_start)
    ascending = None
    for obj in objects[1:]:
        pos = get_position(obj)
        if pos != last_pos:
            asc = pos > last_pos
            if ascending is not None:
                assert ascending == asc, "Inconsistent ordering"
            else:
                ascending = asc
        if abs(pos - last_pos) <= max_span:
            cluster.append(obj)
        else:
            cluster_list.append(cluster)
            cluster = [obj]
            last_pos = pos
    cluster_list.append(cluster)
    return cluster_list


def get_sort_order(objects, key=lambda o: o):
    if len(objects) < 2:
        return 'Constant'
    is_ascending = None
    last_pos = key(objects[0])
    for obj in objects:
        pos = key(obj)
        if pos != last_pos:
            asc = pos > last_pos
            if is_ascending is not None and asc != is_ascending:
                return 'Unsorted'
            is_ascending = asc
            last_pos = pos
    if is_ascending is None:
        return 'Constant'
    return 'Ascending' if is_ascending else 'Descending'


def cluster_by_max_gap(
    objects: List[Any],
    max_gap,
    key=lambda o: o
) -> List[List[Any]]:
    cluster_list = []
    if len(objects) == 0:
        return cluster_list
    cluster = [objects[0]]
    last_pos = key(objects[0])
    for obj in objects[1:]:
        pos = key(obj)
        if abs(pos - last_pos) <= max_gap:
            cluster.append(obj)
        else:
            cluster_list.append(cluster)
            cluster = [obj]
            last_pos = pos
    cluster_list.append(cluster)
    return cluster_list


def get_chromosome_label_and_index(raw_label: str) -> Tuple[str, int]:
    m = re.match(r'(chr)?(\d+|X|Y|M)', raw_label)
    if m is None or len(m.group(2)) == 0:
        return raw_label, sys.maxsize - 1
    if not m.group(1):
        label = 'chr' + raw_label
    else:
        label = raw_label
    ch = m.group(2)
    symbols = {'X': 23, 'Y': 24, 'M': 25}
    if ch in symbols.keys():
        return label, symbols[ch]
    else:
        return label, int(ch)


def _validate_bp(name, value, *, minimum=0):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f'{name} must be an integer in bp')
    if minimum is not None and value < minimum:
        raise ValueError(f'{name} must be an integer in bp >= {minimum}')


@dataclass
class GraphStripeCaller(Task):
    fix_bin_start: bool = False
    skiprows: int = -1
    petcount_col: int = -1
    data_bin_size: int = 5000
    max_fan_cluster_gap: int = 5_000
    max_loop_cluster_gap: int = 15_000
    # Prevent an old positional width from silently becoming a minimum length.
    _: KW_ONLY
    min_stripe_length: int = 20_000
    max_stripe_length: int = -1
    n_quantile_levels: InitVar[Optional[int]] = None
    stripe_gap_threshold: float = 0.0
    stripe_score_holder_exponent: float = 2.0
    describe_percentiles = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
    merge_stripes_threshold: int = 0
    max_merged_stripe_width: int = 80_000
    min_stripe_score: float = DEFAULT_MIN_STRIPE_SCORE
    min_cross_score: float = DEFAULT_MIN_CROSS_SCORE
    merge_method: str = 'exact'
    max_merge_gap: int = 10_000
    max_merge_length_diff: int = 200_000
    min_merge_body_overlap: float = 0.25
    merge_similarity_cutoff: float = 0.5
    merge_orientation: str = 'off'
    input_zero_based: bool = False
    input_half_open: bool = False
    gap_floor_bp: int = 1000
    gap_reference: Optional[str] = None
    save_gap_reference: Optional[str] = None
    first_cluster_weight: float = 1.0
    first_gap_threshold: float = 0.0
    cross_local_method: str = 'asymmetric'
    cross_aggregation: str = 'mean_of_ratios'
    max_fan_cluster_span: int = 20_000
    weight_mode: Optional[str] = None
    weight_col: Optional[int] = None

    def __post_init__(self, n_quantile_levels):
        super().__post_init__()
        if self.weight_mode is None:
            self.weight_mode = 'unit' if self.weight_col is None else 'direct'
        self._validate_settings()
        if n_quantile_levels is not None:
            raise ValueError('Remove n_quantile_levels. Gap scores now use exact empirical midranks.')
        self.fitted_gap_reference = None
        if self.gap_reference is not None:
            self.gap_reference = os.fspath(self.gap_reference)
        if self.save_gap_reference is not None:
            self.save_gap_reference = os.fspath(self.save_gap_reference)
        if self.fix_bin_start:
            self.input_zero_based = self.input_half_open = True

    def _validate_settings(self):
        """Check construction and subsequent changes before processing an input."""
        # Sweeps may supply NumPy scalars. Keep reference and evidence JSON portable.
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, np.generic):
                setattr(self, field.name, value.item())
        if type(self.skiprows) is not int or self.skiprows < -1:
            raise ValueError('skiprows must be -1 or a nonnegative integer')
        col = self.petcount_col
        if col is not None and not isinstance(col, str) and (type(col) is not int or (col != -1 and col < 6)):
            raise ValueError('petcount_col must be -1, a column index >= 6, a header name or None')
        if self.weight_mode not in WEIGHT_MODES:
            raise ValueError(f'weight_mode must be one of {WEIGHT_MODES}')
        if self.weight_mode == 'unit':
            if self.weight_col is not None:
                raise ValueError('Remove weight_col for unit weights')
        elif type(self.weight_col) is not int or self.weight_col < 6:
            raise ValueError('Direct and quantile weights require a zero-based weight_col >= 6')
        _validate_bp('data_bin_size', self.data_bin_size, minimum=1)
        _validate_bp('gap_floor_bp', self.gap_floor_bp, minimum=1)
        self._validate_fan_limits()
        _validate_bp('max_loop_cluster_gap', self.max_loop_cluster_gap)
        self._validate_lengths()
        self._validate_continuity()
        self._validate_merge_options(self.max_merge_length_diff)
        validate_cutoffs(self.min_stripe_score, self.min_cross_score)
        if self.gap_reference is not None and self.save_gap_reference is not None:
            raise ValueError('Choose either gap_reference or save_gap_reference')

    def _validate_lengths(self):
        _validate_bp('min_stripe_length', self.min_stripe_length)
        _validate_bp('max_stripe_length', self.max_stripe_length, minimum=-1)
        if self.max_stripe_length != -1 and self.max_stripe_length < max(1, self.min_stripe_length):
            raise ValueError('max_stripe_length must be -1 or positive and >= min_stripe_length')

    def _validate_fan_limits(self):
        _validate_bp('max_fan_cluster_gap', self.max_fan_cluster_gap)
        _validate_bp('max_fan_cluster_span', self.max_fan_cluster_span)

    def _validate_continuity(self):
        if self.cross_local_method not in CROSS_LOCAL_METHODS:
            raise ValueError(f'cross_local_method must be one of {CROSS_LOCAL_METHODS}')
        if self.cross_aggregation not in CROSS_AGGREGATIONS:
            raise ValueError(f'cross_aggregation must be one of {CROSS_AGGREGATIONS}')
        validate_score('stripe_score_holder_exponent', self.stripe_score_holder_exponent)
        if self.stripe_score_holder_exponent == 0:
            raise ValueError('stripe_score_holder_exponent must be finite and positive')
        validate_score('first_cluster_weight', self.first_cluster_weight)
        for name in ('first_gap_threshold', 'stripe_gap_threshold'):
            validate_score(name, getattr(self, name), unit_interval=True)

    def _read_contacts(self, source):
        """Return ordered cis contacts in the original coordinate convention."""
        if isinstance(source, pd.DataFrame):
            contacts = source
        else:
            if (self.save_gap_reference and os.path.exists(self.save_gap_reference)
                    and os.path.samefile(source, self.save_gap_reference)):
                raise ValueError('Cannot overwrite the interaction input with a gap reference')
            contacts = read_raw_contacts_from_bedpe(
                source, skiprows=self.skiprows, petcount_col=self.petcount_col, weight_col=self.weight_col
            )
        cis = contacts.chromosome_A == contacts.chromosome_B
        self.printer.message(f'Read {len(contacts)} interactions. Excluded {(~cis).sum()} trans contacts.')
        if isinstance(source, pd.DataFrame):
            contacts = order_contacts(contacts.loc[cis].copy())
            if self.weight_col is not None:
                if self.weight_col >= source.shape[1]:
                    raise ValueError('weight_col outside the input DataFrame')
                contacts['weight_input'] = source.iloc[:, self.weight_col].loc[cis]
        elif not cis.all():
            contacts = contacts.loc[cis].copy()
        if self.weight_col is not None:
            values = pd.to_numeric(contacts['weight_input'], errors='coerce').astype(float)
            contacts['weight_input'] = values
            contacts['interaction_weight'] = interaction_weights(values, self.weight_mode)
        elif 'interaction_weight' in contacts:
            contacts = contacts.drop(columns='interaction_weight')
        if 'petcount' not in contacts:
            contacts['petcount'] = 1.0
        return contacts

    def prepare_interactions(self, bedpe_df):
        """Order cis contacts, convert coordinates once and cover each anchor with whole bins."""
        self._validate_settings()
        return self._bin_contacts(self._read_contacts(bedpe_df))

    def _bin_contacts(self, df):
        _validate_bp('data_bin_size', self.data_bin_size, minimum=1)
        if 'source_row' not in df:
            df['source_row'] = df.index
        convert_contact_coordinates(df, input_zero_based=self.input_zero_based,
                                    input_half_open=self.input_half_open)
        for side in ('_A', '_B'):
            RangeSeries(df, suffix=side).bin(self.data_bin_size, 0).assign_to(df)
        return df

    def create_graphs(self, bedpe_df: pd.DataFrame) -> Dict[str, ig.Graph]:
        with self.timer('create_graphs') as t:
            graphs = [
                (*get_chromosome_label_and_index(raw_label), raw_label, graph)
                for raw_label, graph in create_chromosome_graphs(bedpe_df)
            ]
            graphs.sort(key=lambda x: x[1])  # sort by index
            graphs_by_chromosome = {}
            for label, _, raw_label, graph in graphs:
                graphs_by_chromosome[label] = graph
                lab_str = label if label == raw_label else f'{label}("{raw_label}")'
                t.verbose(f'\t{lab_str}: |V|={graph.vcount()}, |E|={graph.ecount()}')
            values = graphs_by_chromosome.values()
            cis = sum(g['cis_contacts'] for g in values)
            retained = sum(sum(g.es['n_contacts']) for g in values if g.ecount())
            edges = sum(g.ecount() for g in values)
            self.graph_counts = dict(
                cis_contacts=cis, unique_anchors=sum(g['unique_anchors'] for g in values),
                vertices=sum(g.vcount() for g in values), edges=edges,
                collapsed_contacts=retained - edges, self_loop_contacts=cis - retained,
            )
            counts = ', '.join(f'{k}={v}' for k, v in self.graph_counts.items())
            t.finished(f'Created {len(values)} graphs. {counts}')
        return graphs_by_chromosome

    def cluster_fans(self, fans):
        """Group anchors in stripe direction by consecutive uncovered gap and outer span."""
        self._validate_fan_limits()
        if not fans:
            return []
        direction = fans[0].direction
        if any(f.direction != direction or f.chromosome != fans[0].chromosome for f in fans):
            raise ValueError('Fan clustering requires one chromosome and direction')

        # Express both directions on an increasing axis. Reflection swaps starts and ends.
        def interval(fan):
            if direction.is_increasing:
                return fan.anchor_start, fan.anchor_end
            return -fan.anchor_end, -fan.anchor_start

        ordered = sorted(fans, key=interval)
        groups = [[ordered[0]]]
        previous = interval(ordered[0])
        first_start, outer_end = previous
        for fan in ordered[1:]:
            start, end = interval(fan)
            # A wide graph vertex remains intact. A zero span only allows exact duplicates.
            gap = max(0, start - previous[1])
            span = max(outer_end, end) - first_start
            if (start, end) != previous and (gap > self.max_fan_cluster_gap or span > self.max_fan_cluster_span):
                groups.append([fan])
                first_start, outer_end = start, end
            else:
                groups[-1].append(fan)
                outer_end = max(outer_end, end)
            previous = start, end
        return groups

    def cluster_loops(self, fans):
        if len(fans) == 0:
            return []
        direction = fans[0].direction
        assert all(f.direction == direction for f in fans)
        fans = sorted(fans, key=lambda f: f.anchor_start)
        blades = itertools.chain.from_iterable(
            zip(f.positions, f.leafs, f.edges, f.edge_ids, itertools.repeat(f)) for f in fans
        )
        return self._cluster_blades(direction, blades)

    def _cluster_blades(self, direction, blades):
        _validate_bp('max_loop_cluster_gap', self.max_loop_cluster_gap)
        blades = direction.sort(blades, key=itemgetter(0))
        loop_clusters = [
            LoopCluster.from_blade_cluster(bc)
            for bc in cluster_by_max_gap(blades, self.max_loop_cluster_gap, itemgetter(0))
        ]
        return loop_clusters

    def reconstruct_stripe(self, group):
        """Recluster only retained edges in one pass, without resurrecting trimmed fan tails."""
        group = sorted(group, key=lambda s: (s.anchor_start, s.id))
        first = group[0]
        if len(group) == 1:
            return first
        attr = Attrs.ANCHOR_START if first.direction.is_increasing else Attrs.ANCHOR_END
        blades, partners = [], {}
        for s in group:
            if (s.graph is not first.graph or s.chromosome != first.chromosome
                    or s.direction != first.direction or s._reference is not first._reference):
                raise ValueError('Cannot reconstruct across graphs, chromosomes, directions or score references')
            for lc in s.loop_clusters:
                for v, edge, eid, fan, partner in zip(lc.leafs, lc.edges, lc.edge_ids,
                                                      lc.fans_by_leaf, lc.edge_partners, strict=True):
                    if eid in partners:
                        raise ValueError(f'Duplicate graph edge {eid} in proposed merge')
                    partners[eid] = partner
                    blades.append((attr.get(v), v, edge, eid, fan))
        clusters = self._cluster_blades(first.direction, blades)
        for lc in clusters:
            lc.edge_partners = tuple(partners[eid] for eid in lc.edge_ids)
        ids = tuple(sorted(i for s in group for i in s.member_ids))
        result = first._derive(clusters, [lc.edge_partners[0] for lc in clusters], ids[0])
        result.member_ids = ids
        return result

    def extract_stripes(self, chromosome_graphs: Dict[str, ig.Graph]) -> List[Stripe]:
        
        def _make_stripes(graph_, fans, current_stripe_id, edge_to_stripe):
            fan_clusters = self.cluster_fans(fans)
            # The historical greedy merger consumes anchors in ascending genomic order.
            if self.merge_method == 'legacy' and fans and not fans[0].direction.is_increasing:
                fan_clusters.reverse()
            stripes = []
            for fan_cluster in fan_clusters:
                loop_clusters = self.cluster_loops(fan_cluster)
                stripe = Stripe(graph_, loop_clusters, stripe_id=current_stripe_id)
                for i, lc in enumerate(loop_clusters):
                    for eid in lc.edge_ids:
                        edge_to_stripe[eid] = (stripe, i)
                stripes.append(stripe)
                current_stripe_id += 1
            return stripes, current_stripe_id

        def _map_adjacent(stripes, e2s_orthogonal):
            for stripe in stripes:
                for i, lc in enumerate(stripe.loop_clusters):
                    try:
                        lc.edge_partners = tuple(e2s_orthogonal[eid] for eid in lc.edge_ids)
                    except KeyError as exc:
                        raise RuntimeError('No orthogonal stripe') from exc
                    stripe.orthogonal_stripes[i] = lc.edge_partners[0]

        with self.timer('extract_stripes') as t:
            all_stripes = []
            stripe_id = 0
            for chromosome, graph in chromosome_graphs.items():
                right_fans, left_fans = fans_in_graph(graph)
                t.verbose(f'\tFans in {chromosome}: R={len(right_fans)}, L={len(left_fans)}')
                e2s_right = {}  # edge to (stripe, loop_cluster_idx)
                e2s_left = {}  # remember: edges (not vertices) are points on the heatmap!
                right_stripes, stripe_id = _make_stripes(graph, right_fans, stripe_id, e2s_right)
                left_stripes, stripe_id = _make_stripes(graph, left_fans, stripe_id, e2s_left)
                _map_adjacent(right_stripes, e2s_left)
                _map_adjacent(left_stripes, e2s_right)
                all_stripes.extend(right_stripes)
                all_stripes.extend(left_stripes)

            t.finished(f'Extracted {len(all_stripes)} raw stripes.')
            return all_stripes

    def calc_stripe_features(self, stripes: List[Stripe]):
        self._validate_settings()
        self.fitted_gap_reference = None
        settings = GapSettings(self.gap_floor_bp, self.data_bin_size,
                               self.max_fan_cluster_gap, self.max_loop_cluster_gap,
                               self.max_fan_cluster_span)
        if self.gap_reference is not None:
            self.fitted_gap_reference = GapReference.load(self.gap_reference, settings)
        if not stripes:
            if self.save_gap_reference is not None:
                raise ValueError('Cannot fit a gap reference without raw clusters')
            return
        with self.timer('calc_stripe_features'):
            offset = 0
            for stripe in stripes:
                stripe.data_start = offset
                offset += len(stripe)
                stripe.data_end = offset
                stripe._measure(self.gap_floor_bp)

            if self.fitted_gap_reference is None:
                raw = np.concatenate([s.features['raw_gap_score'] for s in stripes])
                self.fitted_gap_reference = GapReference.fit(raw, settings)
            reference = _ScoreReference(self.fitted_gap_reference, self.stripe_score_holder_exponent,
                                        self.first_cluster_weight, all_partners=self.merge_method == 'exact',
                                        cross_local_method=self.cross_local_method,
                                        cross_aggregation=self.cross_aggregation,
                                        weighted=self.weight_mode != 'unit')
            for stripe in stripes:
                stripe._score_intrinsic(reference)
            for stripe in stripes:
                stripe._score_cross()
            if self.save_gap_reference is not None:
                self.fitted_gap_reference.save(self.save_gap_reference)

    def _trim_end(self, stripe):
        # Both directions are already ordered outward from the anchor.
        # Minimum length is an eligibility test on the retained prefix.
        q = stripe.features['gap_score']
        if q[0] < self.first_gap_threshold:
            return 0
        if not self.stripe_gap_threshold and self.max_stripe_length == -1:
            return len(stripe)
        failed = q < self.stripe_gap_threshold
        failed[0] = False
        if self.max_stripe_length != -1:
            failed |= stripe.features['length'] > self.max_stripe_length
        return int(failed.argmax()) if failed.any() else len(stripe)

    def trim_stripe(self, stripe: Stripe, **kwargs) -> Optional[Stripe]:
        while True:
            end = self._trim_end(stripe)
            if end == len(stripe):
                return stripe
            if end == 0:
                return None
            # Dropping the last edge of a fan can change the anchor and prefix scores.
            stripe = stripe.trim(end)

    def trim_stripes(self, stripes: List[Stripe], **kwargs) -> List[Stripe]:
        self._validate_lengths()
        new_stripes = []
        with self.timer('trim_stripes') as t:
            for stripe in stripes:
                new_stripe = self.trim_stripe(stripe)
                if new_stripe is not None:
                    new_stripes.append(new_stripe)
            t.finished(f'Obtained {len(new_stripes)} trimmed stripes from {len(stripes)} raw stripes.')
        return new_stripes

    def _structural_failure(self, s, *, min_length=None, merged=False):
        """One rule for trimmed parents and reconstructed proposals."""
        if min_length is None:
            min_length = self.min_stripe_length
        if s.length < min_length:
            return 'length'
        # A distal vertex belongs to one cluster, each supported by at least one edge.
        if len(s.loop_clusters) < 2:
            return 'clusters'
        # Explicit replay of the previous orientation policies only.
        if self.merge_orientation == 'strict' or (self.merge_orientation == 'constituent' and not merged):
            if s.features['orientation_score'].max() < 0.5:
                return 'orientation'
        return None

    def merge_rejection(self, stripe):
        """Return the failing structural rule for a rebuilt proposal, or None."""
        if self._trim_end(stripe) != len(stripe):
            return 'trimming'
        return self._structural_failure(stripe, merged=True)

    def filter_stripes(
            self, stripes,
            min_length=None,
            *,
            min_gap_score=0.0,
            min_stripe_score=0.0,
            min_cross_score=0.0,
    ):
        """Apply structural eligibility, with optional score cutoffs for direct API calls."""
        _validate_bp('min_length', self.min_stripe_length if min_length is None else min_length)
        validate_score('min_gap_score', min_gap_score, unit_interval=True)
        validate_cutoffs(min_stripe_score, min_cross_score)
        filtered_stripes = []
        for s in stripes:
            if self._structural_failure(s, min_length=min_length):
                continue
            if min_stripe_score and s.features['stripe_score'][-1] < min_stripe_score:
                continue
            if min_gap_score and s.features['worst_gap_score'][-1] < min_gap_score:
                continue
            if min_cross_score and s.aggregate_cross_score < min_cross_score:
                continue
            filtered_stripes.append(s)
        return filtered_stripes

    def _validate_merge_options(self, max_length_diff):
        if self.merge_orientation not in ('off', 'strict', 'constituent'):
            raise ValueError("merge_orientation must be 'off', 'strict' or 'constituent'")
        if self.merge_method != 'exact' and self.merge_orientation == 'constituent':
            raise ValueError('Constituent-only orientation requires exact reconstruction')
        _validate_bp('max_merge_gap', self.max_merge_gap)
        _validate_bp('max_merged_stripe_width', self.max_merged_stripe_width)
        _validate_bp('max_merge_length_diff', max_length_diff)
        validate_score('min_merge_body_overlap', self.min_merge_body_overlap, unit_interval=True)
        validate_score('merge_similarity_cutoff', self.merge_similarity_cutoff, unit_interval=True)
        # Legacy overlap is signed. A negative value requires separation.
        _validate_bp('merge_stripes_threshold', self.merge_stripes_threshold, minimum=None)
        if self.merge_method == 'legacy':
            return
        if self.merge_method not in ('exact', 'exact-v1'):
            raise ValueError("merge_method must be 'exact', 'exact-v1' or 'legacy'")
        if self.merge_stripes_threshold != 0:
            raise ValueError('merge_stripes_threshold controls legacy overlap only. '
                             'Use max_merge_gap for exact merging or select merge_method="legacy".')

    def refine_stripes(self, all_stripes, max_length_diff=None):
        """Optimize over valid proposals and singletons using the frozen raw reference."""
        if max_length_diff is None:
            max_length_diff = self.max_merge_length_diff
        self._validate_merge_options(max_length_diff)
        if self.merge_method == 'legacy':
            return self._refine_legacy(all_stripes, max_length_diff)

        buckets = {}
        for stripe in all_stripes:
            key = (str(stripe.direction), str(stripe.chromosome))
            buckets.setdefault(key, []).append(stripe)
        refined = []
        # Preserve the caller's L then R ordering, including for shuffled input.
        for key in sorted(buckets, key=lambda k: (k[0], get_chromosome_label_and_index(k[1])[1], k[1])):
            proposals = {}

            def accept(group):
                if self.merge_method == 'exact-v1':
                    stripe = reduce(Stripe.merge, group)
                    if self._trim_end(stripe) != len(stripe):
                        return False
                else:
                    stripe = self.reconstruct_stripe(group)
                    if self.merge_rejection(stripe) is not None:
                        return False
                proposals[group] = stripe
                return True

            groups = exact_groups(
                buckets[key], max_gap=self.max_merge_gap, max_width=self.max_merged_stripe_width,
                max_length_diff=max_length_diff, min_overlap=self.min_merge_body_overlap,
                cutoff=self.merge_similarity_cutoff,
                accept=accept,
            )
            for group in groups:
                if len(group) == 1:
                    refined.append(group[0])
                else:
                    refined.append(proposals[group])
        return refined

    def _refine_legacy(self, all_stripes, max_length_diff):
        """Replay the original greedy pass with the corrected scoring and chromosome flush."""
        left_stripes, right_stripes = [], []
        for stripe in all_stripes:
            (left_stripes if stripe.direction == 'L' else right_stripes).append(stripe)
        new_stripes = []
        for stripes in (left_stripes, right_stripes):
            prev: Optional[Stripe] = None
            for s in stripes:
                if prev and prev.chromosome != s.chromosome:
                    new_stripes.append(prev)
                    prev = None
                if prev:
                    if prev.anchor_end - s.anchor_start <= self.merge_stripes_threshold \
                        and s.anchor_end - prev.anchor_start <= self.max_merged_stripe_width \
                        and abs(s.length - prev.length) <= max_length_diff:
                        proposal = prev.merge(s)
                        if self._trim_end(proposal) == len(proposal):
                            prev = proposal
                            continue
                    new_stripes.append(prev)
                    prev = s
                else:
                    prev = s
            if prev:
                new_stripes.append(prev)
        return new_stripes

    @classmethod
    def get_stripes_dataframe(cls, stripes: List[Stripe]):
        records = (
            (
                s.chromosome, str(s.direction), s.id,
                s.anchor_start, s.anchor_end, s.width,
                s.start, s.end, s.length,
                s.n_fans, len(s.loop_clusters), s.n_leafs, s.n_edges,
                s.features['stripe_score'][-1],
                s.aggregate_cross_score
            )
            for s in stripes
        )
        columns = [
            'chromosome', 'direction', 'stripe_id',
            'anchor_start', 'anchor_end', 'width',
            'start', 'end', 'length',
            'n_fans', 'n_loop_clusters', 'n_leafs', 'n_edges',
            'stripe_score',
            'mean_cross_score'
        ]
        return pd.DataFrame.from_records(records, columns=columns).set_index(
            ['chromosome', 'direction', 'stripe_id'])

    def save_stripes(self, stripes: List[Stripe], output_file: str):
        df = self.get_stripes_dataframe(stripes)
        df.to_csv(output_file, sep='\t', quoting=csv.QUOTE_NONE)

    def save_stats(self, stripes: List[Stripe], output_dir: str):

        """Describe the final leaf scores of the selected calls."""
        with self.timer('analyze_features') as t:
            frame = pd.DataFrame({
                name: np.concatenate([s.features[name] for s in stripes]) if stripes else np.empty(0)
                for name in FEATURES
            })
            stats = frame.describe(percentiles=self.describe_percentiles).T
            stats.to_csv(os.path.join(output_dir, 'feature_stats.csv'))
            t.print('Feature stats:\n' + stats.to_string(float_format='%.3f'))
            if frame.empty:
                return
            for name, values in frame.items():
                fig, ax = plt.subplots(figsize=(8, 6))
                ax.hist(values, bins=50)
                ax.set(xlabel=name, ylabel='Count')
                fig.savefig(os.path.join(output_dir, f'dist_{name}.png'), dpi=200)
                plt.close(fig)
                if name != 'length':
                    fig, ax = plt.subplots(figsize=(8, 6))
                    ax.plot(frame.length, values, 'b.', alpha=0.3)
                    ax.set(xlabel='length', ylabel=name)
                    fig.savefig(os.path.join(output_dir, f'len_{name}.png'), dpi=200)
                    plt.close(fig)

    def raw_pipeline(self, input_) -> List[Stripe]:
        self._validate_settings()
        if isinstance(input_, dict):
            return self._raw_from_graphs(input_)
        return self._raw_from_contacts(self._read_contacts(input_))

    def _raw_from_contacts(self, contacts):
        with self.timer('processing raw interactions') as t:
            bedpe_df = self._bin_contacts(contacts)
            t.finished(f'Binned {len(bedpe_df)} cis interactions.')
        return self._raw_from_graphs(self.create_graphs(bedpe_df))

    def _raw_from_graphs(self, graphs):
        if self.weight_mode != 'unit' and any(
                g.ecount() and 'interaction_weight_sum' not in g.es.attributes() for g in graphs.values()):
            raise ValueError('Weighted calling requires graphs prepared with interaction weights')
        raw_stripes = self.extract_stripes(graphs)
        self.calc_stripe_features(raw_stripes)
        return raw_stripes

    def candidate_pipeline(self, input_, *, evidence_dir=None) -> List[Stripe]:
        """Return all refined candidates before either output score cutoff."""
        if evidence_dir is not None:
            self._validate_settings()
            if isinstance(input_, dict):
                raise ValueError('Evidence export requires input contacts, not prebuilt graphs')
            contacts = self._read_contacts(input_)
            if not contacts.index.is_unique or contacts.index.nlevels != 1 or contacts.index.hasnans:
                raise ValueError('Evidence requires a unique, non-null, single-level contact index')
            if 'source_row' in contacts:
                raise ValueError('source_row is reserved for the input index')
            raw_stripes = self._raw_from_contacts(contacts.copy())
        else:
            raw_stripes = self.raw_pipeline(input_)
        stripes = self.trim_stripes(raw_stripes)
        filtered = self.filter_stripes(stripes)
        refined = self.refine_stripes(filtered)
        if evidence_dir is not None:
            source = None if isinstance(input_, pd.DataFrame) else str(input_)
            save_evidence(evidence_dir, self, source, contacts, raw_stripes, refined)
        return refined

    def select_output(self, candidates: List[Stripe]) -> List[Stripe]:
        """Apply both inclusive final cutoffs to the same refined candidates."""
        validate_cutoffs(self.min_stripe_score, self.min_cross_score)
        return [s for s in candidates if s.features['stripe_score'][-1] >= self.min_stripe_score
                and s.aggregate_cross_score >= self.min_cross_score]

    def full_pipeline(self, input_, *, evidence_dir=None) -> List[Stripe]:
        """Return the filtered gStripe calls used for downstream analysis."""
        return self.select_output(self.candidate_pipeline(input_, evidence_dir=evidence_dir))


def tuple_converter(elem_type=float, length=None, sep=','):
    def _tuple_converter(tuple_str):
        elem_strs = tuple_str.split(sep)
        if length is not None and len(elem_strs) != length:
            raise ValueError(f"Invalid length of tuple: actual={len(elem_strs)}, required={length}")
        result = tuple(elem_type(s.strip()) for s in elem_strs)
        return result

    return _tuple_converter


def main():
    parser = argparse.ArgumentParser(description="Call stripes using gStripe graph stripe-calling method.")
    parser.add_argument('input_file', help="Input bedpe file.")
    parser.add_argument('output_dir', help="Output dir.")
    parser.add_argument('--name', '-n', help="Output name (defaults to basename of input file.")
    parser.add_argument('--evidence', action='store_true', help="Export candidates, leaves and supporting loops")
    parser.add_argument('--min-stripe-length', '--min_stripe_length', type=int,
                        default=GraphStripeCaller.min_stripe_length,
                        help='Minimum full stripe length in bp, inclusive (default %(default)s)')
    parser.add_argument('--max-stripe-length', '--max_stripe_length', type=int,
                        default=GraphStripeCaller.max_stripe_length,
                        help='Maximum full stripe length in bp, inclusive (default %(default)s for unlimited)')
    parser.add_argument('--stats', '-s', action='store_true', help="Save statistics and plots to output directory?")
    parser.add_argument('--verbose', '-v', action='store_true', help="More verbose info (console log level=DEBUG)")
    parser.add_argument('--quiet', '-q', action='store_true', help="Suppress all console output")
    parser.add_argument('--loglevel', '-l', type=str.upper, choices=tuple(LOG_LEVELS),
                        help="Logging level for file", default='DEBUG')
    bins = parser.add_argument_group('Input coordinates (default: one-based inclusive)')
    bins.add_argument('--skiprows', type=int, default=GraphStripeCaller.skiprows,
                      help='Lines to skip before header detection (default %(default)s for automatic)')
    bins.add_argument('--petcount-col', '--petcount_col', type=int, default=GraphStripeCaller.petcount_col,
                      help='Zero-based support column (default %(default)s for automatic)')
    bins.add_argument('--data-bin-size', '--data_bin_size', type=int, default=GraphStripeCaller.data_bin_size,
                      help='Positive bin size in bp (default %(default)s)')
    bins.add_argument('--input-zero-based', '--input_zero_based', action='store_true',
                      help='Count positions from zero instead of one')
    bins.add_argument('--input-half-open', '--input_half_open', action='store_true',
                      help='Treat each end as exclusive instead of inclusive')
    bins.add_argument('--fix-bin-start', '--fix_bin_start', action='store_true',
                      help='Legacy shorthand for --input-zero-based --input-half-open')
    fans = parser.add_argument_group('Initial clustering')
    fans.add_argument('--max-fan-cluster-gap', '--max_fan_cluster_gap', type=int,
                      default=GraphStripeCaller.max_fan_cluster_gap,
                      help='Maximum uncovered gap in bp between consecutive anchors (default %(default)s)')
    fans.add_argument('--max-fan-cluster-span', '--max_fan_cluster_span', type=int,
                      default=GraphStripeCaller.max_fan_cluster_span,
                      help='Maximum outer span in bp of grouped anchors, 0 for identical coordinates only (default %(default)s)')
    fans.add_argument('--max-loop-cluster-gap', '--max_loop_cluster_gap', type=int,
                      default=GraphStripeCaller.max_loop_cluster_gap,
                      help='Maximum distance in bp from the first distal position (default %(default)s)')
    scoring = parser.add_argument_group('Gap scoring')
    scoring.add_argument('--weight-mode', '--weight_mode', choices=WEIGHT_MODES,
                         help='Interaction weights for stripe continuity (default unit, direct with a column)')
    scoring.add_argument('--weight-col', '--weight_col', type=int,
                         help='Zero-based numeric input column, e.g. 6 for the seventh field')
    scoring.add_argument('--gap-floor-bp', '--gap_floor_bp', type=int, default=GraphStripeCaller.gap_floor_bp,
                         help='Positive lower bound in bp for gap and partial length (default %(default)s)')
    continuity = {
        'stripe_score_holder_exponent': 'Power mean exponent, 1 for arithmetic or 2 for quadratic',
        'first_cluster_weight': 'Weight of the first cluster in the stripe score, later weights are 1',
        'first_gap_threshold': 'Minimum score to start a stripe, independent of the first weight',
        'stripe_gap_threshold': 'Stop before the first later gap scoring below this threshold',
    }
    for name, description in continuity.items():
        scoring.add_argument('--' + name, '--' + name.replace('_', '-'), type=float,
                             default=getattr(GraphStripeCaller, name),
                             help=description + ' (default: %(default)s)')
    scoring.add_argument('--cross-local-method', '--cross_local_method', choices=CROSS_LOCAL_METHODS,
                         default=GraphStripeCaller.cross_local_method,
                         help='Combine adjacent gap scores along and across a stripe (default %(default)s)')
    scoring.add_argument('--cross-aggregation', '--cross_aggregation', choices=CROSS_AGGREGATIONS,
                         default=GraphStripeCaller.cross_aggregation,
                         help='Combine cluster scores for output and filtering (default %(default)s)')
    refs = scoring.add_mutually_exclusive_group()
    refs.add_argument('--gap-reference', '--gap_reference', metavar='JSON',
                      help='Use a previously fitted gap distribution instead of fitting on this input')
    refs.add_argument('--save-gap-reference', '--save_gap_reference', metavar='JSON',
                      help='Save the empirical gap distribution fitted on this input')
    add_score_arguments(parser)
    merge_help = {
        'merge_method': 'Reconstruct exact groups, replay exact-v1 concatenation or use legacy greedy merging',
        'merge_orientation': 'Optional historical orientation filter on parents and rebuilt groups (strict) or parents only (constituent)',
        'max_merge_gap': 'Maximum uncovered gap in bp between consecutive group members (exact)',
        'max_merged_stripe_width': 'Maximum combined anchor span in bp',
        'max_merge_length_diff': 'Maximum absolute difference in full stripe lengths in bp',
        'min_merge_body_overlap': 'Minimum fraction of the longer body covered by both stripes (exact)',
        'merge_similarity_cutoff': 'Subtract this value from each within-group distal Jaccard similarity (exact)',
        'merge_stripes_threshold': 'Maximum signed anchor overlap in bp (legacy only)',
    }
    merging = parser.add_argument_group('Stripe merging')
    choices = {'merge_method': ('exact', 'exact-v1', 'legacy'),
               'merge_orientation': ('off', 'strict', 'constituent')}
    for name, description in merge_help.items():
        default = getattr(GraphStripeCaller, name)
        merging.add_argument('--' + name, '--' + name.replace('_', '-'), default=default, type=type(default),
                             choices=choices.get(name),
                             help=description + ' (default: %(default)s)')
    args = parser.parse_args()
    try:
        caller = from_argparse_args(GraphStripeCaller, args)
    except ValueError as exc:
        parser.error(str(exc))

    output_dir = args.output_dir
    input_file = args.input_file
    output_name = args.name if args.name else os.path.basename(input_file)
    log_file = os.path.join(output_dir, f'{output_name}.gstripe.log')
    if not os.path.exists(output_dir):
        os.mkdir(output_dir)
    
    logger = logging.getLogger(__name__)
    console_level = 'INFO'
    if args.quiet:
        console_level = logging.CRITICAL + 1
    elif args.verbose:
        console_level = 'DEBUG'
    setup_logger(
        logger,
        console_level=console_level,
        file_level=args.loglevel,
        log_file=log_file
    )
    printer = MessagePrinter(quiet=args.quiet, verbose=args.verbose, logger=logger)

    caller.logger = logger
    caller.printer = printer
    logger.info('Caller settings %s', caller)
    with Timer('main', printer) as t:
        prefix = os.path.join(output_dir, output_name)
        try:
            candidates = caller.candidate_pipeline(
                input_file, evidence_dir=prefix + '.evidence' if args.evidence else None
            )
        except ValueError as exc:
            parser.error(str(exc))
        stripes = caller.select_output(candidates)
        caller.save_stripes(candidates, prefix + '.gstripes_raw.tsv')
        caller.save_stripes(stripes, prefix + '.gstripes_filtered.tsv')
        t.message(f'Saved {len(candidates)} candidates to {prefix}.gstripes_raw.tsv')
        t.message(f'Saved {len(stripes)} filtered calls to {prefix}.gstripes_filtered.tsv')
        if args.stats:
            stats_dir = os.path.join(output_dir, output_name)
            t.message(f'Saving stats to "{stats_dir}"')
            if not os.path.exists(stats_dir):
                os.mkdir(stats_dir)
            caller.save_stats(stripes, stats_dir)
        t.finished(f'All done.')


if __name__ == '__main__':
    main()
