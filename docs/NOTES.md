# Biohub — Cell Tracking During Development

Competition: https://www.kaggle.com/competitions/biohub-cell-tracking-during-development
Deadline: **2026-09-29 23:59 UTC** · $60k · Research · code competition (notebook rerun, hidden test swapped in)

## Task
3D+time zebrafish embryo microscopy. Per timepoint, detect cell centroids; link across time; flag divisions.
Output = tracking graph (nodes + edges) as CSV.

## Data
- `.zarr` v3, array at `0/`, shape `(T,Z,Y,X)` ≈ `(100,64,256,256)` uint16, one chunk per t at `0/c/{t}/0/0/0`.
- Voxel scale (z,y,x) = **(1.625, 0.40625, 0.40625) µm**.
- GT `.geff` dirs: `nodes/ids`, `nodes/props/{t,z,y,x}/values`, `edges/ids` (N,2).
- **GT is sparse** — not every cell labelled. `estimated_number_of_nodes` in geff `zarr.json` = est. true count.
- Folder = `{embryo_id}_{fov}`. **Train/test embryo-disjoint.** Train has only 2 embryos (`44b6`, `6bba`).

## Metric  (`external/scorer/src/tracking_cellmot/metrics.py`)
```
score = adj_edge_jaccard + 0.1 * division_jaccard
J     = TP / (TP+FP+FN)                       # edges; endpoints matched <=7um, bipartite
ratio = (N_pred - n_total) / n_total          # n_total = estimated_number_of_nodes
J_adj = max(0, J * (1 - 0.1 * ratio))         # ALPHA = 0.1
```
- `adj_edge_jaccard` weight-averaged per sample by `w = TP+FP+FN`; `division_jaccard` micro-averaged.
- **`ratio < 0` inflates the score above 1.0.** Under-predicting node count is rewarded — real tradeoff
  against edge recall. `--det-threshold` is the direct knob. Worth a sweep.
- Divisions only worth 0.1 and hard; several strong public entries predict none.

## QUARANTINE - unverified external claims

Hearsay about other people's pipelines, measured on detections we did not build.
**Not admissible as a premise for any design decision.** An item leaves quarantine
only when we measure it ourselves. See docs/EDA_FINDINGS.md for what we measured.

- "Multi-scale DoG + Hungarian reaches ~0.83." - still unverified.
- "Detection is the biggest lever." - still unverified as stated, but our own
  metric analysis independently implies detection *recall* dominates, for a
  different and verifiable reason (over-prediction is nearly free; see below).
- "Division edges hurt the score." - RESOLVED by measurement, and the claim was
  misleading. Ignoring divisions costs only 0.117 % of GT edges. Adding imprecise
  ones can hurt because a wrong edge touching a matched node enters the
  denominator. The 0.1 division term is independent of both.
- "Gap closing is roughly neutral." - REFUTED, and replaced by something stronger:
  it is an *exact no-op*. 100 % of GT edges span dt=1, and the metric drops any
  edge with dt != 1 before scoring. Never spend time on long-range gap closing.
- "Public LB ~21 % of test, private ~79 %." - still a participant claim, unofficial.
- "Most public 0.94+ notebooks share the same baseline detections." - unverified.
- Public LB values (top 0.970) - observable, used only as a coordinate system.

## Local setup
- `external/scorer` = official repo `royerlab/kaggle-cell-tracking-competition`.
  We use **exactly two things** from it: the patched metric (so what we optimise
  locally is what Kaggle runs) and the geff/CSV format contract. Its baseline
  model and its default hyper-parameters are deliberately not used.
- `.venv` - python 3.12, torch 2.11+cu128 (RTX 5070 Ti / Blackwell sm_120).
- Our pipeline lives in `src/biohub/`, entry points in `scripts/`.

## Plan
1. **EDA first, and it decides scope.** `scripts/eda.py` measures GT edge
   temporal span, second-daughter edge fraction, inter-cell spacing, per-frame
   displacement, and GT sparsity. These set the physical priors *and* decide
   whether gap-closing and divisions are trunk or post-processing.
2. Set detector/linker priors from those measurements. Replace every placeholder
   in `TrackConfig`.
3. First LOEO number from the self-developed trunk (detect -> advect -> associate).
   Verify the CSV round-trip while we are at it.
4. First submission, purely to establish the LOEO -> LB mapping. Not to chase a score.
5. Improve the trunk where LOEO says it is weak - measured, not assumed.
6. Add gap-closing and divisions at the priority the EDA numbers dictate.
7. Calibrate the node-count operating point against the exact metric, using an
   image-derived count estimate so it stays self-normalising.

Decision rule throughout: **a change ships only if it improves LOEO.** Public LB
is used to check that the LOEO -> LB mapping is sane, never as the thing we optimise.

## Private-LB-first constraints  (decided 2026-09-05)

Reported in discussion 739570 (participant claim, not official): public LB is ~21% of the
test set, private ~79%. Large shake-up expected.

Structural observation: most public 0.94+ notebooks post-process the **same**
`biohub-tracking-support-pack` baseline detections. Their errors are highly correlated — if
those detections degrade on private embryos, the whole cluster drops together. Building our
own detector makes our failure modes uncorrelated with that cluster, which is itself worth
rank on a relative leaderboard.

Design rules we hold ourselves to:

1. **LOEO is the only trusted metric.** Leave-one-embryo-out over the 2 train embryos.
   Any change that lifts in-embryo CV but not LOEO is treated as overfit and dropped.
   Public LB is used only to validate that the LOEO->LB mapping is sane.
2. **No constant operating points.** `N_true` is invisible at test time and the node
   penalty is *multiplicative*, so a threshold tuned to `N_pred ~ 0.9*N_true` on train
   embryos can fail hard on a private embryo with different density/brightness. Detection
   thresholds must be derived from the *test volume itself* (intensity quantiles,
   scale-space response distribution, image-derived count estimate).
3. **Prefer inference-time-adaptive components.** Registration motion fields, temporal
   consistency, neighbourhood consistency are all computed on the test video itself and
   carry no train-embryo parameters. This is the core private-LB advantage of the
   self-developed route.
4. **Divisions stay high-precision.** Division FP costs on both terms; private division
   morphology may differ. Prefer under-reporting.
5. **Hedge the final two submissions:** one max-public, one max-LOEO-robust. Never both
   tuned to public.

## Where our strategy actually comes from

To keep the quarantine honest, the reasoning behind every strategic choice, and
what it rests on:

| Decision | Rests on |
|---|---|
| Self-supervised detection + motion | Train has 2 embryos, test is embryo-disjoint. Structural fact from the data description. |
| LOEO as the only trusted metric | Same. Nothing to do with anyone else's CV. |
| No constant thresholds | `N_true` is invisible at test time and its penalty is multiplicative. Read off the official metric source. |
| Divisions affect both terms | A division node has 2 outgoing GT edges; 1-to-1 matching can match at most 1. Derived from the metric definition. |
| Don't overfit public LB | Generic code-competition reasoning plus embryo-disjoint test. Holds whatever the true public/private ratio is. |

None of these depend on a public notebook being right.

## Placeholders that are NOT tuned values

These defaults in `TrackConfig` are arbitrary starting points, not results. They
must be replaced by values derived from `scripts/eda.py` on real data:
`sigmas_um`, `nms_radius_um`, `response_quantile`, `max_link_dist_um`,
`consensus_k`.

## Provenance discipline

**Every archived measurement records what it was computed on.** Three numbers were
found attached to the wrong object in one session, none of them a modelling error:
a detector conclusion measured on a checkpoint nobody runs, a post-processing gain
priced on a graph cache three configs stale, and the same gain priced in the
opposite module order from the one the code calls.

Three lines catch all three, and they cost nothing at write time:

| kind of measurement | stamp |
|---|---|
| anything using external weights | file **sha256** |
| anything using a graph cache | the **config** that wrote it |
| anything measuring a pipeline stage | the **module order** it ran in |

`run_track.py` writes these into both the scored record and a `PROVENANCE.json`
beside any saved graphs. `work/graphs_v6` and `work/graphs_v2` are retro-stamped
with what could still be recovered; their code hashes are gone.

The drift audit asks *what is claimed to be running and is not*. This asks the
complement: *what was this number computed on, and is that still the thing?*
A number does not go stale loudly -- it stays correct about an object that moved.

## Disk discipline

The competition archive is deleted after extraction is *verified* (structure
present, first and last frames decode, a GT graph loads). Data is re-downloadable,
so the archive carries no information the extracted tree does not.

Standing constraint: **do not pre-cache training crops to disk.** The obvious way
to speed up training a detector is to write out fixed crops, which would add tens
of GB and would also freeze the sampling distribution. Sample crops on the fly
from the zarr instead - chunks are one timepoint each, so random-timepoint access
is already cheap. Caches that stay allowed, because they are tiny: detection point
sets, predicted graphs, model weights.

## Measured facts that drive the design  (2026-09-06, full 199-sample scan)

Full write-up in docs/EDA_FINDINGS.md. The load-bearing ones:

1. **Over-prediction is nearly free.** A predicted edge enters the Jaccard
   denominator only if an endpoint matched a GT node that itself has a GT edge
   (`pred_valid = out_valid | in_valid`). GT labels ~0.6 % of cells, so edges among
   unlabelled cells are invisible to the metric. The only cost of over-detecting is
   the node-count ratio penalty: 2x the detections costs a factor 0.9, which pays
   off if edge Jaccard rises more than ~11 % relative.
   => Push detection **recall**; precision matters only on the labelled fraction.
2. **Long-range gap closing is an exact no-op** (see quarantine entry). The only
   useful variant is interpolating a missing node at t+1 plus two dt=1 edges.
   *Built 2026-09-08* as `close_one_frame_gaps`, wired into `track_sample` after
   the span filter and before the fork module. Ceiling +0.018 edgeJ over 1,188
   in-gate holes; implementation covers 0.62 of them. This item sat priced and
   unbuilt for two months, which is what prompted the reverse audit in
   EDA_FINDINGS.
3. **Divisions are an independent 0.1-point module.** 151 events over 199 samples,
   0.117 % of GT edges. High leverage per unit effort, high variance.
4. **Cells/frame spans 38-786 (20x).** Constant thresholds cannot work - this is now
   measured, not a stylistic preference.
5. **The two embryos differ sharply** (369 vs 165 cells/frame; 0.77 % vs 5.37 %
   labelled), so LOEO is a demanding generalisation test.
6. **GT nearest-neighbour spacing (23.4 um) is NOT cell spacing** - it is the spacing
   of *labelled* nodes at 0.6 % sampling. Nucleus scale must come from imagery;
   density arguments put nucleus radius around 4-7 um.
