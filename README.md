# GStripe

Graph-based architectural stripe caller.

We now write the method name as **GStripe** (formerly **gStripe**). The Python package `gstripe`, class names, commands and repository URL remain unchanged.

## Development and testing

Use Python 3.12 for the PyRanges 1 comparison and test extras. From this checkout run

```sh
python -m pip install -e '.[test,stats]'
python -m pytest -q
python -m gstripe.gstripe examples/basic_test.bedpe out --input-zero-based --input-half-open --evidence
python -m gstripe.evidence out/basic_test.bedpe.evidence/candidates.tsv out/selected.tsv \
    --min_stripe_score 0.5 --min_cross_score 1
```

### Input coordinates and binning

The caller defaults to **one-based inclusive** input. For BEDPE with consecutive bins such as `[0, 5000)` and `[5000, 10000)`, pass **both** `--input-zero-based --input-half-open`. The two flags are independent. In Python use `GraphStripeCaller(input_zero_based=True, input_half_open=True)` for that BEDPE convention.

| Input convention | CLI flags | First 5 kb as start, end |
|---|---|---|
| One-based inclusive | None | 1, 5000 |
| Zero-based inclusive | `--input-zero-based` | 0, 4999 |
| One-based half-open | `--input-half-open` | 1, 5001 |
| Zero-based half-open | `--input-zero-based --input-half-open` | 0, 5000 |

Hyphens and underscores are interchangeable in these flags. The legacy shorthand `--fix_bin_start` or `fix_bin_start=True` now enables both flags. The old start adjustment switches have been removed.

Both anchors are converted to zero-based half-open intervals before binning. Subtract the input origin from both endpoints and add one to the end for inclusive input. Intervals must be nonempty and start at or beyond the input origin. A single base has equal start and end only in inclusive input. The raw BEDPE reader preserves the input convention.

Round starts down and ends up on a zero-origin grid of `data_bin_size` bp (default 5,000). For example, `[4999, 5001)` becomes `[0, 10000)` and `[5000, 10000)` stays unchanged. A multi-bin interval remains one anchor. Graph vertices combine transitively overlapping anchors. Touching anchors stay separate. Stripe coordinates are zero-based half-open in both output tables, with width and length computed by subtraction.

The log reports input and trans counts. Graph totals count distinct binned anchors, vertices, edges, extra retained contacts collapsed onto those edges, and contacts removed as self-loops. The last three counts sum to the cis contact count. Each edge sums the support of its source rows. Use `--evidence` to trace the rows.

### Output and final score filters

Use `<name>.gstripes_filtered.tsv` as the GStripe result for analysis. Each run also writes `<name>.gstripes_raw.tsv` with every refined candidate before final score filtering. Both tables use the same schema, IDs and order. The default name is the input filename including its extension. Use `--name` to change it.

A stripe must pass **both** inclusive cutoffs after merging.

| Parameter | Default | Applied to |
|---|---:|---|
| `--min_stripe_score` | 0.6 | Terminal stripe score |
| `--min_cross_score` | 1.5 | Selected stripe-level cross score (default mean of local ratios) |

The caller and `python -m gstripe.evidence` use the same defaults. To try other cutoffs, pass the raw TSV to the latter command. Set both thresholds to zero to retain every candidate. Refiltering leaves the original files unchanged when you choose a new output path.

In Python, `GraphStripeCaller().full_pipeline(path)` returns the filtered calls. To obtain both sets in a single run, call `candidates = caller.candidate_pipeline(path)` followed by `calls = caller.select_output(candidates)`. The optional evidence file `candidates.tsv` matches the raw output. Evidence `raw.tsv` describes an earlier stage before trimming and merging.

### Parameter validation and migration

The CLI checks caller settings before creating output. The Python API checks them at construction and again when running a pipeline, including after a parameter sweep changes a setting. Both final score cutoffs must be finite and nonnegative. Values above the attainable range select no calls. The same rules apply to `gstripe.evidence` and `refilter()`.

- Specify distances as integers in bp. Bin size and gap floor must be positive. Clustering distances, merge limits and minimum stripe length allow zero. The signed overlap parameter is specific to legacy merging.
- Set `--max-stripe-length` to −1 for unlimited length (default) or a positive length at least as large as `--min-stripe-length`. Both limits are inclusive.
- `--max-loop-cluster-gap 0` keeps repeated contacts at the same distal position together. Negative values are invalid.
- The two gap score minima, minimum merge body overlap and merge similarity cutoff lie in [0, 1]. The power exponent must be positive and the first cluster weight can be zero. All must be finite.

Remove `--max_stripe_width`, `--max_workers` and `--force_multiprocessing` from old commands. They had no effect and are now rejected. Use `--max-fan-cluster-span` for initial grouping and `--max-merged-stripe-width` for merge proposals. Each caller invocation runs serially. Schedule independent inputs in parallel in the workflow. In Python, use keyword arguments for all options after `max_loop_cluster_gap` to avoid reinterpreting a former positional width as a length.

### Interaction weights

The default gives every interaction a weight of 1. To weight stripe continuity by a score, use a **zero-based** column number. The first six BEDPE fields are coordinates, so the seventh field is column 6. The CLI and Python use the same numbering.

| Mode | CLI example | Interaction weight |
|---|---|---|
| Unit | Omit both options | 1, even if a PET count is available |
| Direct | `--weight-col 7` | Use field eight unchanged. Every weight must be finite and in (0, 1]. |
| Quantile | `--weight-mode quantile --weight-col 6` | Rank field seven from low to high. Divide each average rank by the largest average rank. |

Both column modes accept integers and decimals. Direct mode also accepts `--weight-mode direct` explicitly. Quantile mode accepts any finite numeric score, including zero and negative values. Higher values always give greater or equal weight. For scores where smaller values are better, reverse their ordering before calling. The caller rejects invalid values instead of clipping them.

For example, PET counts of 1, 1, 4 and 20 have ranks 1.5, 1.5, 3 and 4, yielding weights 0.375, 0.375, 0.75 and 1. All ties get identical weights. A constant column yields unit weights. Fit ranks once across all cis input rows before binning, self-loop removal and chromosome splitting. A saved gap reference fixes only the gap distribution. To reuse a fixed weight scale across subsamples, compute weights against that scale in advance and use direct mode.

```sh
python -m gstripe.gstripe loops.bedpe weighted --input-zero-based --input-half-open \
    --weight-mode quantile --weight-col 6 --evidence
```

In Python use `GraphStripeCaller(weight_mode="quantile", weight_col=6, input_zero_based=True, input_half_open=True)`. For a DataFrame, the column index refers to its input column order. The selected column can coincide with `petcount_col` or be a separate numeric field. Using `petcount_col` alone preserves unit weighting.

Each loop cluster gets the arithmetic mean of its original row weights, including rows collapsed into the same graph edge. Rebuilding a merged stripe recomputes these means from the retained rows in each new cluster. The resulting cluster weights stay in (0, 1]. Only the continuity score uses them. Gap normalization, trimming, merge selection, cross scores and output cutoffs are unchanged. Rerun the caller to change weighting.

### Initial fan clustering

Each graph anchor contributes one fan per direction with contacts. Group the fans separately for each chromosome and direction. Scan R fans by increasing anchor start and L fans by decreasing anchor end. Reflecting an interval exchanges its two boundaries, so both scans visit equivalent fans in the same relative order. IDs are local to the run and can change with the scan order.

| Parameter | Default | Inclusive limit |
|---|---:|---|
| `--max-fan-cluster-gap` | 5,000 bp | Uncovered space between consecutive anchors |
| `--max-fan-cluster-span` | 20,000 bp | Outer width from the leftmost start to the rightmost end of the entire group |

Add the next fan only when both limits hold. Otherwise start a new group. A single graph vertex wider than the span remains intact. For example, [0,5), [10,15) and [15,20) kb fit together. Adding [20,25) would exceed the span even though it touches the preceding interval.

At zero gap, touching intervals can still group. At zero span, only identical coordinates can group. The graph already combines identical and overlapping anchors, so setting both limits to zero leaves one fan per graph anchor and direction. This keeps the later stripe merging step active.

```sh
python -m gstripe.gstripe loops.bedpe trial --input-zero-based --input-half-open \
    --max-fan-cluster-gap 0 --max-fan-cluster-span 0
```

Both CLI options accept underscores. In Python use `max_fan_cluster_gap` and `max_fan_cluster_span`. The old `max_fan_cluster_gap` measured start positions relative to the first fan. Refit saved gap references after this change. Distal loop clustering retains its independent 15 kb positional limit.

### Structural filtering

The default caller applies the same two requirements to each trimmed parent and each reconstructed merge proposal.

- At least two distal loop clusters must remain.
- Full stripe length, including the anchor, must be at least `min_stripe_length` bp (default 20,000). Both `--min-stripe-length` and `--min_stripe_length` set this limit. Zero removes the length restriction.

Each cluster contains an edge to at least one distinct distal vertex. A vertex at one position cannot occupy two clusters in the same reconstruction. Two clusters therefore guarantee at least two distinct distal vertices and two graph edges. Both counts remain in the output.

The local ratio of distal span to contributing anchor span remains available as `orientation_score` in the evidence. It has no effect on eligibility by default. L/R direction and cross scoring are unchanged. Changing structural eligibility requires rerunning the caller because it can change which groups merge.

### Stripe merging

The default `--merge_method exact` partitions the eligible, trimmed stripes separately for each chromosome and direction. Every stripe belongs to exactly one group, which may be a singleton. The caller uses the following limits before scoring a proposed merge.

| Parameter | Default | Condition |
|---|---:|---|
| `--max_merge_gap` | 10,000 bp | Maximum uncovered edge-to-edge gap between consecutive anchors in the group |
| `--max_merged_stripe_width` | 80,000 bp | Maximum span from the leftmost anchor start to the rightmost anchor end |
| `--max_merge_length_diff` | 200,000 bp | Maximum absolute difference in full stripe length for every pair |
| `--min_merge_body_overlap` | 0.25 | Every pair must overlap by a positive length covering at least this fraction of the longer body |
| `--merge_similarity_cutoff` | 0.50 | Amount subtracted from the Jaccard similarity of each within-group pair |
| `--merge_orientation` | `off` | For historical comparisons, `strict` checks orientation on parents and reconstructed groups, and `constituent` checks only parents. |

Sort each group's anchors by start. Touching and overlapping anchors have gap zero. For example, three 10 kb anchors starting at 0, 20 and 40 kb pass the gap rule together. If the middle anchor is assigned elsewhere, the two remaining anchors have a 30 kb gap and cannot merge. The body excludes the anchor and runs from anchor end to stripe end for R, or from stripe start to anchor start for L.

For each stripe, take the set of distinct distal vertices in its retained loop clusters. The pair similarity is the size of the intersection divided by the size of the union. The caller maximizes the sum of `similarity - merge_similarity_cutoff` over **all pairs within each group**. Singletons contribute zero. A weak pair can be part of a stronger group. At equal total gain to 12 decimal places, prefer more groups, then lexicographically smaller sorted member IDs. An isolated pair at exactly 0.50 stays separate.

For each positive-gain proposal the caller pools all retained edges in one pass and rebuilds the distal clusters. Each edge and its original support count once. The existing loop clustering rule orders distal vertices outward, using starts for R and ends for L. A cluster extends up to 15 kb by default from its first position. Pooling can therefore join or split original clusters. This 15 kb rule is independent of the 10 kb consecutive anchor gap.

Rebuilt stripes must pass [structural filtering](#structural-filtering) and require no further trimming under the gap and maximum length settings. The optional historical orientation check requires at least one cluster with `orientation_score` ≥ 0.5. Use `--merge-orientation strict` with exact merging to replay the previous default.

The solver excludes failed groups before optimization. It can select a different merge or keep the parents separate. A failed pair can still participate in a valid larger group. Dynamic programming operates on blocks separated by gaps that no group can bridge. Its worst-case cost grows exponentially with local density inside the span limit. Each output keeps the smallest member ID and exposes all input IDs in `stripe.member_ids`. The two output score cutoffs apply only after partitioning.

For comparison, use `--merge_method exact-v1` for the previous exact partition with concatenated clusters, or `--merge_method legacy` for the greedy pass. Both replays use first-edge scoring. The legacy-only `--merge_stripes_threshold` sets maximum signed anchor overlap in bp (default 0). All merge options accept hyphens or underscores. Equivalent Python settings include `GraphStripeCaller(merge_orientation="constituent")`.

### Scoring and trimming

Measure outward along the stripe. For a right-facing stripe, the first gap is `max(0, first_start - anchor_end)`. For a left-facing stripe use `max(0, anchor_start - first_end)`. Later gaps are the uncovered distance between consecutive distal clusters. Overlap and touching give zero. Partial length still reaches from the opposite anchor boundary to the far edge of the current cluster.

For gap G and partial length L, the raw continuity score is `max(0, -log10(max(G, F) / max(L, F)))`. The positive integer floor F is `--gap-floor-bp` (default 1,000). The floor applies to scoring only. The evidence tables report the measured gaps in bp.

For example, a right-facing anchor [0, 20) kb with clusters [10, 30), [30, 50), [50, 70) and [80, 85) kb has gaps of 0, 0, 0 and 10 kb. Partial lengths are 30, 50, 70 and 85 kb. The first raw score is log10(30/1) = 1.4771.

The default reference includes one observation per raw cluster across the whole input, including first clusters, single-cluster stripes and both directions, before trimming or merging. The normalized gap score is the exact fraction of reference observations below the raw value plus half the fraction tied. For [0.1, 0.2, 0.2, 0.2, 0.5, 0.9], a value of 0.2 gets 2.5/6 and 0.3 gets 4/6. Values outside the observed range get 0 or 1. An entirely tied population scores 0.5 at the shared value. This replaces the old interpolation grid. Remove `n_quantile_levels` from old configurations.

#### Continuity and termination

Each gap has a normalized score `q` between zero and one. These four caller options accept hyphens or underscores on the CLI. The Python names use underscores.

| Option | Default | Effect |
|---|---:|---|
| `stripe_score_holder_exponent` | 2 | Positive power p. Use 1 for an arithmetic mean and 2 for a quadratic mean. |
| `first_cluster_weight` | 1 | Nonnegative weight w of the first gap in the cumulative stripe score. Later gaps have weight 1. |
| `first_gap_threshold` | 0 | Discard a stripe if its first gap score is below this minimum. |
| `stripe_gap_threshold` | 0 | Starting at the second cluster, stop before the first score below this minimum. |

Both thresholds are inclusive minima in [0, 1]. To apply the former single threshold to the entire sequence, set **both** thresholds to that value. At the defaults, gap scores never terminate a stripe.

For a prefix of k ≥ 2 clusters, let u be the [mean interaction weight](#interaction-weights) in each cluster. Compute the stripe score as `((w*u1*q1^p + sum(ui*qi^p for i = 2…k)) / (w*u1 + sum(ui for i = 2…k)))^(1/p)`. The first-cluster multiplier w is independent of the interaction weights. A first weight of zero excludes the first gap from this mean. Its score remains available for first-gap eligibility, the empirical distribution and orthogonal comparisons. A one-cluster prefix reports q1 for diagnostics and cannot pass structural filtering. The evidence field `worst_gap_score` still tracks the minimum including the first gap.

For example, consider scores [0.625, 0.8125, 0.3125, 0.9375]. With a first minimum of 0.6 and later minimum of 0.4, retain the first two clusters. An arithmetic mean with first weight 0.5 gives (0.5 × 0.625 + 0.8125) / 1.5 = 0.75. The final strong cluster cannot restore a stopped stripe.

```sh
python -m gstripe.gstripe loops.bedpe trial --input-zero-based --input-half-open \
    --stripe-score-holder-exponent 1 --first-cluster-weight 0.5 \
    --first-gap-threshold 0.05 --stripe-gap-threshold 0.2 --evidence
```

Changing these settings requires rescoring from cluster data or rerunning the caller. The final TSV alone supports only the two final cutoffs. The same saved gap reference can be used across all four controls.

#### Reusing a reference

Use the same loop caller, resolution and preprocessing when comparing sequencing depths. Fit on one full input and reuse its reference in multiple runs. Both commands below assume zero-based half-open input.

```sh
python -m gstripe.gstripe full.bedpe full --input-zero-based --input-half-open --save-gap-reference full.json
python -m gstripe.gstripe subset.bedpe subset --input-zero-based --input-half-open --gap-reference full.json
```

In Python pass `save_gap_reference="full.json"` or `gap_reference="full.json"` to `GraphStripeCaller`. The distribution used in the most recent run is available as `caller.fitted_gap_reference`. The JSON stores distinct scores and cumulative counts. Loading requires matching bin size, floor and initial fan and loop clustering limits. An empty input can use an existing reference but cannot fit one. Fitting and loading are mutually exclusive. Keep reference files with the input provenance for each experiment.

#### Cross scoring and trimming

Each cluster has a longitudinal score `L` and an orthogonal score `W`. Use the current and following normalized gap scores in outward order. At a terminal cluster use the one available value. Compute all raw gap scores first. Exact merging uses every distinct (raw orthogonal stripe, cluster index) reached by the cluster's edges. Average the local partner scores to obtain `W`. Repeated edges to a partner position do not increase its weight. An absent partner is an error.

| `--cross-local-method` | Longitudinal | Per orthogonal partner |
|---|---|---|
| `asymmetric` (default) | Maximum | Minimum |
| `mean` | Arithmetic mean | Arithmetic mean |
| `max` | Maximum | Maximum |
| `min` | Minimum | Minimum |

For example, with the same adjacent gap scores 0.8 and 0.3 in both directions, the default local ratio is 0.8 / 0.3 ≈ 2.67. The three symmetric rules each give 1 in this example.

| `--cross-aggregation` | Stripe-level score |
|---|---|
| `mean_of_ratios` (default) | `mean(L / max(W, 0.01))` |
| `ratio_of_means` | `mean(L) / max(mean(W), 0.01)` |

Each retained cluster has equal weight. Apply the floor only where division occurs. For two clusters with L = [0.75, 0.75] and W = [0.99, 0], the mean of ratios is about 37.88. The ratio of means is about 1.52. Thresholds should be calibrated separately for each definition.

```sh
python -m gstripe.gstripe loops.bedpe trial --input-zero-based --input-half-open \
    --cross-local-method mean --cross-aggregation ratio_of_means --evidence
```

The Python options are `cross_local_method` and `cross_aggregation`. Both CLI spellings also accept underscores in option names. The settings are frozen on each scored stripe and inherited during trimming and reconstruction. The existing TSV field `mean_cross_score` always holds the selected aggregate, also available as `stripe.aggregate_cross_score`. Refiltering uses this recorded value. Keep the log or evidence metadata with each run to identify the definition. Individual `cross_score` values remain local ratios in both modes.

Stop before the first cluster exceeding the maximum length or failing its applicable gap threshold. Recompute the retained prefix with the same frozen reference and original partner links. If trimming narrows the anchor, the recalculated gaps must still pass. Require at least two clusters and the minimum full length. A merged proposal requiring further trimming is ineligible. Final filtering uses the terminal stripe score and the selected cross aggregate over all retained clusters, regardless of first weight. Settings are recorded in the log. The optional `--stats` output describes leaf values of calls passing final filters.

<a id="evidence-schema-6"></a>

### Evidence schema 7

Schema 7 records the mode, column and aggregation rule in `run.json`. The table `interactions.tsv` contains the applied `interaction_weight` and, for column modes, the original `weight_input`. In the leaf tables `interaction_weight` is the cluster mean before the first-cluster multiplier. The historical `weight` field still reports summed PET support and can exceed 1.

Graph and stripe coordinates are zero-based half-open. The cis rows in `interactions.tsv` retain the input coordinates in genomic order, including self-loops. The effective input flags, coordinate convention, graph counts and gap reference mode and size are in `run.json`. Schema 6 adds cross-score diagnostics and records the local method, aggregation, partner rule and denominator floor in `score_semantics`.

Use IDs within one run. With `--evidence`, `run.json` records settings and scoring semantics. `raw.tsv` describes stripes before trimming. `candidates.tsv` matches the unfiltered output.

- `leaves.tsv` has one row per raw cluster. Join `raw_stripe_id` to `raw.tsv`. The distinct raw IDs for a final `stripe_id` give its members. `n_final_clusters` is zero for a discarded cluster and can exceed one after reconstruction. Only a single final assignment populates `final_order` and `final_*`. Only a single scoring partner populates `scoring_partner_id`.
- `cross_scores.tsv` gives `mean_l`, `mean_w`, `mean_of_ratios` and `ratio_of_means` for every raw and final stripe. Join on `stage` and `stripe_id`.
- `final_leaves.tsv` has one row per final cluster keyed by `stripe_id` and zero-based `final_order`. Use the terminal `stripe_score` and either average `cross_score` or form the ratio from mean `l_score` and mean `w_score` with the floor above. Averaging the repeated values in `leaves.tsv` would count some clusters more than once.
- `partners.tsv` records each scored raw partner position and its local score once per scored cluster. Use `stage`, `stripe_id` and `cluster_index` to identify a cluster. The index is `partial_size - 1` for raw clusters and `final_order` for final clusters. `partner_leaf_id` always points to a raw leaf.
- `support.tsv` links each raw `leaf_id`, reciprocal raw partner and graph edge to its final assignment, including split clusters. Join `source_row` to `interactions.tsv` for original coordinates and weights. Each retained interaction contributes to both directions. Count distinct source rows across directions. Edge IDs are local to a chromosome.

### Reading contacts and comparing calls

The shared BEDPE reader uses whitespace or a comma for CSV. Pass `coord_cols` in A/B order and extra triples of source index, name and dtype for custom layouts. Paired fields ending in `_A` and `_B` follow endpoint swaps. Support detection prefers count, observed, petcount and PET over collapsed counts. An integer seventh field in headerless seven-column files is treated as ChIA-PIPE support. Set `petcount_col` to an explicit zero-based column or header name in Python, or to None to ignore support. The caller excludes trans interactions.

```python
from gstripe.comparison import compare_stripe_sets, compare_striping_domain_sets

anchors = compare_stripe_sets(calls, by_A="dataset", on_A="cell")
domains = compare_striping_domain_sets(first, second, on_A="cell", on_B="cell_line")
```

Use a combined dataframe grouped by dataset or pass two dataframes. Grouping fields may be columns or index levels. Match within chromosome and direction by default. To pool directions pass `inner_on=("chromosome",)`. Intervals are half-open. Touching intervals require positive tolerance. Domains merge strictly overlapping stripe bodies within each group. The result exposes `pairs`, `unmatched_A`, `unmatched_B` and `counts`. Counts use unique IDs per group, with matched counts m, totals n and fractions p for each side. Domain IDs identify unions. The comparison module requires the compare extra and works independently of plotting.

## Release requirements

* Python >= 3.10
* Operating system: Linux *(Ubuntu 20.04 or higher, recommended)* or Windows 10 *(or higher)*.
* All the dependencies listed in `pyproject.toml`, notably `numpy >= 2.0.0` and `igraph >= 0.11.5`.

## Install GStripe v1.2

In a Python environment meeting the requirements above, install the tagged version used for the paper.

```sh
python -m pip install "git+https://github.com/SFGLab/gStripe.git@v1.2"
```

This version writes both unfiltered and filtered stripe tables. Earlier versions on PyPI may have different defaults.

## Usage

Run `python -m gstripe.gstripe input_interactions_file.bedpe output_directory`. The caller writes both [output tables](#output-and-final-score-filters) and a log. Select the [input coordinate convention](#input-coordinates-and-binning) before running.
