"""Versioned evidence tables and final (post-refinement) score selection."""
import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from .scoring import CROSS_AGGREGATIONS, CROSS_FLOOR, aggregate_cross_score, validate_cutoffs


DEFAULT_MIN_STRIPE_SCORE = 0.6
DEFAULT_MIN_CROSS_SCORE = 1.5


def add_score_arguments(parser):
    parser.add_argument('--min_stripe_score', '--min-stripe-score', type=float, default=DEFAULT_MIN_STRIPE_SCORE,
                        help='Minimum terminal stripe score, inclusive (default %(default)s)')
    parser.add_argument('--min_cross_score', '--min-cross-score', type=float, default=DEFAULT_MIN_CROSS_SCORE,
                        help='Minimum selected cross score, inclusive (default %(default)s)')


FEATURES = ('length', 'loop_count', 'weight', 'gap_size', 'orientation_score',
            'raw_gap_score', 'gap_score', 'stripe_score', 'worst_gap_score',
            'l_score', 'w_score', 'cross_score', 'interaction_weight')


def _write_clusters(out, raw, refined):
    """Write each scored partner position once and each final cluster once."""
    final = {}
    with (out / 'partners.tsv').open('w', newline='') as pf, (out / 'final_leaves.tsv').open('w', newline='') as ff:
        partners = csv.writer(pf, delimiter='\t', lineterminator='\n')
        leaves = csv.writer(ff, delimiter='\t', lineterminator='\n')
        partners.writerow(['stage', 'stripe_id', 'cluster_index', 'partner_leaf_id', 'local_score'])
        leaves.writerow(['stripe_id', 'final_order', 'leaf_start', 'leaf_end', 'n_edges', *FEATURES])
        for stage, stripes in [('raw', raw), ('final', refined)]:
            for s in stripes:
                for i, leaf in enumerate(s.loop_clusters):
                    for other, j, score in s.partner_scores(i):
                        partners.writerow([stage, s.id, i, other.data_start + j, score])
                    if stage == 'final':
                        leaves.writerow([s.id, i, leaf.leafs_start, leaf.leafs_end, len(leaf),
                                         *(s.features[f][i] for f in FEATURES)])
                        for eid in leaf.edge_ids:
                            key = (s.chromosome, str(s.direction), eid)
                            if key in final:
                                raise ValueError(f'Edge assigned to two final clusters: {key}')
                            final[key] = (s, i)
    return final


def save_evidence(directory, caller, source, contacts, raw, refined):
    """Map raw clusters to reconstructed clusters through retained graph edges."""
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    caller.save_stripes(raw, out / 'raw.tsv')
    caller.save_stripes(refined, out / 'candidates.tsv')
    with (out / 'cross_scores.tsv').open('w', newline='') as cf:
        writer = csv.writer(cf, delimiter='\t', lineterminator='\n')
        writer.writerow(['stage', 'stripe_id', 'mean_l', 'mean_w', *CROSS_AGGREGATIONS])
        for stage, stripes in [('raw', raw), ('final', refined)]:
            for s in stripes:
                f = s.features
                writer.writerow([stage, s.id, f['l_score'].mean(), f['w_score'].mean(),
                                 *(aggregate_cross_score(f, name) for name in CROSS_AGGREGATIONS)])
    final = _write_clusters(out, raw, refined)
    partners = {(s.chromosome, str(s.direction), edge): s.data_start + i
                for s in raw for i, leaf in enumerate(s.loop_clusters) for edge in leaf.edge_ids}
    with (out / 'leaves.tsv').open('w', newline='') as lf, (out / 'support.tsv').open('w', newline='') as sf:
        leaves = csv.writer(lf, delimiter='\t', lineterminator='\n')
        support = csv.writer(sf, delimiter='\t', lineterminator='\n')
        leaves.writerow(['leaf_id', 'raw_stripe_id', 'partial_size', 'chromosome', 'direction',
                         'leaf_start', 'leaf_end', 'scoring_partner_id', 'stripe_id', 'final_order',
                         'partial_length', *FEATURES[1:],
                         *('final_' + name for name in FEATURES), 'n_final_clusters'])
        support.writerow(['leaf_id', 'partner_leaf_id', 'source_row', 'edge_id', 'stripe_id', 'final_order'])
        for stripe in raw:
            opposite = 'L' if stripe.direction.is_increasing else 'R'
            for i, leaf in enumerate(stripe.loop_clusters):
                leaf_id = stripe.data_start + i
                scoring = stripe.scoring_partners(i)
                sole_partner = scoring[0][0].data_start + scoring[0][1] if len(scoring) == 1 else None
                # The 15 kb span starts at the first position of a cluster. A new
                # leading edge can therefore split a raw cluster between final ones.
                assignment = [final.get((stripe.chromosome, str(stripe.direction), eid), (None, None))
                              for eid in leaf.edge_ids]
                candidates = {s for s, _ in assignment}
                if len(candidates) != 1:
                    raise ValueError(f'Inconsistent final stripe for raw leaf {leaf_id}')
                candidate = candidates.pop()
                orders = {i for _, i in assignment if i is not None}
                order = next(iter(orders)) if len(orders) == 1 else None
                final_values = ([candidate.features[f][order] for f in FEATURES]
                                if order is not None else [None] * len(FEATURES))
                stripe_id = candidate.id if candidate is not None else None
                leaves.writerow([leaf_id, stripe.id, i + 1, stripe.chromosome, stripe.direction,
                                 leaf.leafs_start, leaf.leafs_end, sole_partner,
                                 stripe_id, order, *(stripe.features[f][i] for f in FEATURES),
                                 *final_values, len(orders)])
                for edge, (_, position) in zip(leaf.edges, assignment, strict=True):
                    partner_id = partners[stripe.chromosome, opposite, edge.index]
                    support.writerows((leaf_id, partner_id, row, edge.index, stripe_id, position)
                                      for row in edge['source_row'])
    if caller.weight_mode == 'unit':
        contacts = contacts.assign(interaction_weight=1.)
    contacts.to_csv(out / 'interactions.tsv', sep='\t', index_label='source_row')
    reference = caller.fitted_gap_reference
    metadata = {'schema_version': 7,
                'interaction_weighting': dict(mode=caller.weight_mode, column=caller.weight_col,
                                              column_origin=0, cluster='mean of retained input rows',
                                              quantile='average rank / maximum average rank across input cis rows'
                                              if caller.weight_mode == 'quantile' else None),
                'gap_scoring': dict(method='uncovered-gap-empirical-midrank',
                                    reference='fixed' if caller.gap_reference else 'input',
                                    observations=reference.size if reference else 0),
                'source': source, 'caller': asdict(caller),
                'coordinates': 'zero-based half-open except interactions.tsv (input convention)',
                'graph_counts': caller.graph_counts,
                'score_semantics': dict(local=caller.cross_local_method, denominator_floor=CROSS_FLOOR,
                                        mean_cross_score=caller.cross_aggregation,
                                        partners=('mean across distinct raw partner positions'
                                                  if caller.merge_method == 'exact' else 'first-edge raw partner'))}
    (out / 'run.json').write_text(json.dumps(metadata, indent=2) + '\n')


def refilter(path, min_stripe_score=DEFAULT_MIN_STRIPE_SCORE, min_cross_score=DEFAULT_MIN_CROSS_SCORE):
    """Apply inclusive final thresholds without recomputing any graph or score."""
    validate_cutoffs(min_stripe_score, min_cross_score)
    frame = pd.read_csv(path, sep='\t', float_precision='round_trip')
    return frame.loc[(frame.stripe_score >= min_stripe_score)
                     & (frame.mean_cross_score >= min_cross_score)]


def main():
    parser = argparse.ArgumentParser(description=refilter.__doc__)
    parser.add_argument('candidates')
    parser.add_argument('output')
    add_score_arguments(parser)
    args = parser.parse_args()
    try:
        selected = refilter(args.candidates, args.min_stripe_score, args.min_cross_score)
    except ValueError as exc:
        parser.error(str(exc))
    selected.to_csv(args.output, sep='\t', index=False)


if __name__ == '__main__':
    main()
