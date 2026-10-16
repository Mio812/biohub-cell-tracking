# Final checklist — Biohub cell tracking (deadline 2026-09-29 23:59 UTC)

Hand-tick freeze: **2026-09-24**. Tick again before the deadline. Tick by
**reference number**, never by score. If nothing is ticked, Kaggle keeps the
two best *public* submissions, which drops the hedge and may pick a knob read.

## 0. THE TICK — do exactly this on 2026-09-24 and again before 2026-09-29 23:59 UTC

Kaggle has no API for selecting submissions: open
<https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/submissions>, find each row by its
**reference number** (the leftmost column, not the score), and tick its "Use for Final Score" box. Two boxes, no more.

| slot | tick this ref | what it is | why |
|---|---|---|---|
| 1 | **56567153** (K953 dl9, read **0.966**, 09-26) | the public 0.953 base (repair deadline 9 h) + J2 + M (widez θ 0.70) + fork veto θ_v 0.4 + C | the D125/D121 rule passed (scored, read > 0.950); bed vs v6 +0.0123, hidden-like +0.003–0.006; the gold shot |
| 2 | **56477501** (v6, read **0.958**) | the V30 base + E+ + J2 + M + fork veto + C | the floor under max-of-two: a different base, same measured layers; +0.0162 over the no-M stack on private-like draws |

**TICKED — confirmed by the user 2026-09-27 07:52 UTC: the leader selected 56567153 (c-m-j-k953-dl9 V1) + 56477501 (c-m-j-e-base V6).**
**UPDATED 2026-09-26 11:55 UTC — the pair is 56567153 + 56477501.**
**Daily check 2026-09-28 00:00 UTC:** rank 25 at 0.966; gold 0.968, silver 0.956, bronze 0.954; >= 0.953 now 836 teams. No public
notebook above 0.953; the rise is public-board knob probing (discussion 743929). The pair stays.
**FINAL REPAIRS 2026-09-27 09:00 UTC (D146 + operational):** (1) `scripts/m_deployed.py` replicates the deployed M cell edge for
edge on all 199 films; (2) `work/submit_fusion_c-m-j-e-base/` restored to the EXACT ticked Version 6 source (byte-identical to
Kaggle's latest version; the unpushed v7 θ 0.65 build that sat there is gone; see TICKED_V6_README.txt); dl9's local source is
cell-identical to Kaggle's Version 1; (3) **every script that can submit (15) now exits unless `BIOHUB_ALLOW_SUBMIT=1`**, and
`scripts/run_m7.sh` is retired outright. Nothing was pushed or submitted. Tick both by reference number (the leader, dfgtde). Do not
tick 56552077 (the teammate's accidental anatomy submission, no score) or 56347472 (the no-M ticket, retired by the K953 rule).
If nobody ticks, Kaggle takes the two best public scores = 56567153 (0.966) + 56462011 (v5, 0.959) — also acceptable.
Board at 11:52 UTC 09-26: **rank 17 of 3,925 at 0.966 = exactly the gold line** (19 teams ≥ 0.966); silver 0.954, bronze 0.953.

A candidate is *vetoed* only if its public read falls more than 2 sd of that pair's public-draw noise below an earlier
candidate (v5/v6 vs v3: 0.006; v6 vs v5: 0.0014) — see the amendment in section D89/D88 below. Ties and sub-noise gaps go to
the later version, because the bed, not the public 58, is the instrument.

**SUBMITTED 09-26 02:37 UTC: K953 = `c-m-j-k953-dl9` v1 = ref 56567153** (visible run 22 min clean; gate passed: J guard ok —
8 transitions relinked; M guard ok — 32 forks added, 27 vetoed; C guard ok). **READ 0.966 (09-26, scored within ~9 h: no timeout).**
**Rule (registered 09-25, before the read): scored and read > 0.950 → tick 56477501 + 56567153. Errored (no score) → submit
`bash scripts/run_k953.sh c-m-j-k953` and apply the same rule to its ref. ≤ 0.950 → the tick stays 56477501 + 56347472.**
The read never replaces v6 and is never compared with v6 to choose.

**Do not tick two M candidates.** They differ by one measured layer each and are ~0.99 correlated; the second slot is worth
far more as the M-free draw.

## 1. What ships — two slots, scored as the MAX of the two on private

> **HISTORY — SUPERSEDED.** The table in this section is the 09-16 pair (56347472 / 56347474). The pair to tick is in **§0**:
> **56567153 + 56477501**. Never tick from this table.

Kaggle uses the best private score among the selected submissions (Kaggle
FAQ / discussions 432319, 394588). So the second slot is not "main plus
insurance": it is the highest-expected, most decorrelated alternative, and
the catastrophe insurance (C) lives INSIDE both slots.

| slot | what | kernel | ref | public |
|---|---|---|---|---|
| 1 | base (sweep on) + E+ + J2 + C | `yuyizhu/biohub-fusion-c-j-e-base` v1 (102 min, clean) | **56347472** | **0.948** |
| 2 | base + dc199 + E+ + J2 + C | `yuyizhu/biohub-fusion-c-j-e-dc199` v1 (107 min, clean) | **56347474** | 0.947 |
| (superseded 09-19) | base + E + C / base + dc199 + E + C | c-e-base / c-e-dc199 | 56264586 / 56264591 | 0.947 / 0.947 |

Why the base and not nosweep: three sweep reads at 0.947 vs three nosweep reads at 0.946 with byte-identical stub outputs — unexplained, so the finals sit on the block's exact configuration. Fallback for either slot on a veto read (≤ 0.944): the base 56212973.

E passed (0.946); the noE row below is not used.

Reads that decided this (comparator nosweep 56241139 = 0.946):
- dc199-ns 56241144 = 0.945 (−0.001): reverted from the MAIN by the registered rule;
  kept as slot 2 because it is a different model with a mechanism (both-embryo
  veto) and a noise-level read — in a max-of-two the decorrelated draw is worth
  ~0.56σ by itself, and the mechanism is upside on top.
- detune-ns 56241147 = 0.944 (−0.002): does not ship anywhere (E[private] ≤ 0).
- e-nosweep 56241539 = 0.946 (= nosweep): E ships in both slots (+0.0005 on 87 GT films).

Both slots are submitted on 2026-09-16 (quota), each read once as a veto:
≤ 0.943 (nosweep − 0.003) drops that slot back to the already-submitted
version without the wrappers (nosweep 56241139 / e-nosweep 56241539 /
dc199-ns 56241144). Then the hard stop.

Assemblies (all built, verified by `scripts/verify_final.py`, guarded cells):

| survivors | slot 1 | slot 2 |
|---|---|---|
| E passes (it did) | `c-e-base` | `c-e-dc199` |
| (nosweep-based, built, not used) | `c-e-nosweep` | `c-e-dc199-ns` |
| E fails | `c-nosweep` (v2) | `c-dc199-ns` |

Also built (not planned): e-detune-ns, c-e-detune-ns, detune-dc199-ns, e-detune-dc199-ns, c-e-detune-dc199-ns, c-detune-ns.

GPU quota: ~45 min left this week after the two runs; nothing else runs before the weekly reset. If a slot's hidden rerun fails or reads ≤ 0.944, tick the fallback: base 56212973 (slot 1) / dc199-ns 56241144 (slot 2).

### 1b. J changes the pair (2026-09-15 12:10 UTC)

J = jump-aware relink (D55–D59): the field of view jumps 5–17 um at ~6% of
transitions; the stack links to 2-um impostors there. Image-measured shift +
compensated relink = **+0.0051 on 87 GT films, both embryos, no film worse than
−0.001**. Read variant `j-e-nosweep` v1 = **56264598 = 0.946** (= nosweep: J v0 invisible on the public 58; reads verified to work on the hidden set by probe 56276004). J2 stays in the finals as option value; expected private 0 to +0.008.

If J's read is not a veto, the final pair becomes (after the weekly quota reset,
visible runs ~110 min each, then submit, then tick):

| slot | what | kernel |
|---|---|---|
| 1 | base + E+ + J2 + C | `c-j-e-base` (E+ → J2 → C; +0.0085 on 87 GT films; VERIFY OK; hidden set has < 2% frozen frames so J2 is option value) |
| 2 | **shakeup hedge: base with its 12 public-tuned constants at pre-tuning values (detune) + E+ + J2 + C** | `c-j-e-detune` (VERIFY OK; registered 2026-09-19 00:25 UTC before its read). Under max-of-two it can only add; its upside sits exactly in the scenario the public board cannot show — the block's constants, tuned on 58 public videos, hurting on the 141 private ones (public share 29%; past microscopy boards kept 36–97% of the medal zone). Expected public 0.944–0.945 by construction (detune-ns read 0.944). Veto: ≤ 0.941 → alternate below. |
| rule for slot 2 (registered 2026-09-19 00:55 UTC, before any number) | `anatomy-detune-ns` = the de-tuned notebook on the 87 GT films (pushed after the finals; `work/anatomy_detune_out/`). **Knob value on GT = score(anatomy-ns) − score(anatomy-detune-ns)** (the tuned block minus the de-tuned one, out-of-sample for the public tuning). If it is ≤ 0 (the 12 constants do not generalize beyond the public videos) → slot 2 = `c-j-e-detune` (needs read ≥ 0.942). If it is > 0 on both embryos (the constants are real) → the shakeup hedge has no upside → slot 2 = `c-j-e-dc199` (needs read ≥ 0.945; else c-e-dc199 56264591). Mixed sign → `c-j-e-detune` (the hedge costs nothing under max-of-two). |
| alt 2 | base + dc199 + E+ + J2 + C | `c-j-e-dc199` (VERIFY OK) — the both-embryo DeepCenter veto; a coin-flip draw (dc199-ns read −0.001), used only if c-j-e-detune's visible run or read fails; if its own read ≤ 0.944 → c-e-dc199 56264591 |
| ~~2~~ | ~~sjlee101's HOCT-veto lineage verbatim + C~~ | `c-hoct` **withdrawn 2026-09-17** (D69–D72: HOCT's veto measured on the production graph is +0.0013 over E+, but +0.00015 once frozen/jump transitions are excluded — the training-only artefact again; their mode 2 is −0.0056 on 44b6 with −0.10 single-film tails; not worth a slot or ~2.5 h of quota) |

Fallbacks stay: c-e-base / c-e-dc199 (submitted 09-16), then base 56212973.
Order inside a final is E → J → C (E's positions-only veto cannot see the
compensated 12-um edges, so it must run before J).

**Running (2026-09-19 00:18 UTC, quota reset day; the scheduled task did not fire, started by hand):** `scripts/run_finals.sh` → `work/run_finals.log` (c-j-e-base then c-j-e-dc199) and `scripts/run_hedge.sh` → `work/run_hedge.log` (c-j-e-detune, parallel session). Refs: **c-j-e-detune v1 = 56346048** (visible run 127 min clean: E+ removed 96/118,324, J2 13 transitions, C 0 flags, all guards ok; submitted 02:30 UTC 09-19). **c-j-e-base v1 = 56347472** (visible run 102 min clean, 241,000 rows; submitted 03:48 UTC 09-19). **c-j-e-dc199 v1 = 56347474** (107 min clean; submitted 03:48 UTC). **Reads (09-19): c-j-e-base 56347472 = 0.948** (the first 0.948 of this lineage: rank 183 of 3,741, inside silver (187) by 4 on the public board; the 0.948 group is ranks 138–213, the block 214–896); c-j-e-dc199 56347474 = 0.947; c-j-e-detune 56346048 = 0.946. **GT-bed knob test (D76, `anatomy-detune-ns`): the 12 constants are worth +0.00085 on the 87 GT films, positive on both embryos (44b6 +0.0038, 17/4 films; 6bba +0.0005, 32/32), +0.0012 on artefact-light films; per-film sd 0.0053 → a +0.002 public difference of this kind flips sign on 141 private videos with P ≈ 0.000.** By the registered rule (constants real on both embryos → the shakeup hedge has no upside): **slot 2 = c-j-e-dc199 56347474**; c-j-e-detune stays unselected.

## HISTORY (SUPERSEDED — the current pair is in §0: 56567153 + 56477501): THE PAIR TO TICK (updated 2026-09-21 16:00 UTC): **56415028 (slot 1, c-m-j-e-base v2, 0.950)** and **56347472 (slot 2, c-j-e-base, 0.948)**.

v2 read 0.950 = v1: by the registered rule (≥ 0.950 → v2, for full coverage and the out-of-fold θ) v2 takes slot 1. Slot 2 stays
the 0.948 without M: the two 0.950s share M, so the insurance draw must be the one that does not (if M hurts on private, both
0.950s lose together). v1 56385833 is the fallback if anything about v2 is ever in doubt.

Read 09-20: c-m-j-e-base 56385833 = **0.950** (rank 100 of 3,769; silver line 188; 98 teams above 0.950). M (D79) is the
first mechanism of ours that moved the board by a full step; by the registered rule it takes slot 1 and the previous 0.948
becomes slot 2 (the insurance draw without M). The nosym family (0.939) and the nosym+M bundle 56385836 (0.939) are dead.

### Slot-2 candidate registered 2026-09-20 02:56 UTC (before its read): `c-j-e-nosym` v1

Slot 1 with ONE change: the safe-division sister-symmetry gate off (`BIOHUB_SAFE_DIV_SISTER_SYMMETRY_TAU` 0.6 → 0). Evidence: D48/D49 — the gate rejects 35/36 true orphan daughter pairs; nosym on the production graphs = div TP +11 / FP +50, +0.0031 (44b6) / +0.0016 (6bba), projected **+0.0005 on the hidden film mix**; no nodes added, no runtime cost. Under max-of-two it can only add. Refs: **c-j-e-nosym v1 = 56380564** (visible run 102 min clean; submitted 04:38 UTC 09-20); c-j-h-e-nosym v1 ref below when it completes. **Rule (updated 03:27 UTC 09-20, still before any read): slot 2 = `c-j-h-e-nosym` (the bundle: nosym + H, pushed 03:27) if its visible run shows H applied to all 4 stubs and its read ≥ 0.947; else `c-j-e-nosym` if its read ≥ 0.947; else c-j-e-dc199 56347474. The two nosym reads are NOT compared with each other (H's expected +0.0003 is below read resolution); the bundle is preferred by construction (higher expected value, same downside under max-of-two).**

Public cutoff projection (three snapshots 09-17/19/20, linear to 09-29): silver seats ≈ 205; teams above 0.948 ≈ 257, above 0.949 ≈ 202, above 0.950 ≈ 154 → **the public silver line on 09-29 ≈ 0.949 (0.950 if the pace picks up)**, not 0.956 (that is rank ~56). We sit at ~0.948 exact; the pair carries +0.0005–0.0008 expected in slot 2 on top. Private decides.

HOCT fast veto (H cell, `scripts/build_fusion_h.py`, verified identical to D72's T0.3 on the bed) measured AFTER J2 on all 87 films (D77): marginal +0.0006 all, +0.0002 44b6, −0.0002 on artefact-light films, 29/12 films — its value sits at jump transitions J2 already fixes; expected ≈ 0 on the hidden set for ~1.5 h of runtime. Built (`c-j-h-e-base`, `c-j-h-e-nosym`, VERIFY OK) but **not pushed**.


 If a run must be redone by hand: `nohup bash scripts/run_finals.sh > work/run_finals.log 2>&1 &`. The script pushes the two finals one after the other, re-pushes hourly while a run errors within 10 min of its push (quota not back yet), submits each completed version with its fixed message, and prints the refs. Reads land ~9 h after each submission.

When the GPU quota is back: `nohup bash scripts/run_finals.sh > work/run_finals.log 2>&1 &` (or the PowerShell `Start-Process` form if the shell is killed with the session) — it verifies, pushes both finals (v1 each), waits for the visible runs (~110 min each, sequential if only one session is free), submits both with fixed messages, and prints the refs. Then record the refs here and tick them.

Bed-to-hidden rule (D72): a gain measured on the 87 training films counts only for its artefact-free-transition part — E+ keeps +0.0003 there, HOCT +0.0001, J2 0. Nothing else is pending; no new mechanism enters a final after this date without that split.



### D79 — the division term opened by a mitosis detector (registered 2026-09-20 05:54 UTC, before any read)

The biggest measured hole: the stack finds 15% of GT divisions (D48), the division term has 0.089 of
headroom and separates the top of the board from the block (discussion evidence). A parent-centric
3D CNN (crops 3 frames × 9 z × 29 × 29 around each node; 148 annotated dividing parents; 5-fold by film
in 6bba + 6bba→44b6 cross-embryo; AUC 0.85–0.89, precision 0.36–0.50 at recall 0.3 among annotated
cells) scores single-child nodes that have an orphan at t+1 within 12 µm (sister 4–16 µm); at θ 0.9 the
nearest orphan becomes the second daughter. Official metric on the 87 GT films after E+ → J2:
**+0.0061 (44b6 +0.0030, 6bba +0.0067; div TP +14 / FP +11; edge TP +13 / FP +12); artefact-free
reading +0.0064** — the first mechanism whose clean reading is not below its full one. Stealing owned
daughters is negative (FP +60 at θ 0.9) and is not shipped. Hidden-mix projection ≈ **+0.004**.
Deployed: 3 seeds trained on all 87 films, θ 0.81 (count-matched to the validated single-model 0.9),
dataset `yuyizhu/biohub-mitosis-v1`; cell M after J2, guarded, deadline 11 h, ~2 s per video here.

| candidate | kernel | rule |
|---|---|---|
| **slot 1 candidate** | `c-m-j-e-base` v1 (E+ → J2 → M → C) pushed 05:54 | read ≥ 0.948 → **slot 1 = this ref**; ≤ 0.947 → slot 1 stays 56347472 |
| **slot 2 candidate** | `c-m-j-h-e-nosym` v1 (nosym + E+ → H → J2 → M → C) pushed 05:56 | read ≥ 0.947 → slot 2 = this ref; else the earlier slot-2 rule (56381152 → 56380564 → 56347474) |

Refs: **c-m-j-e-base v1 = 56385833**, **c-m-j-h-e-nosym v1 = 56385836** (both visible runs clean; submitted 07:57 UTC 09-20; reads ~17:00 UTC). c-j-h-e-nosym v1 = 56381152 (submitted 05:10 UTC).


### 2026-09-20 15:00 UTC — nosym VETOED: c-j-e-nosym 56380564 = 0.939, c-j-h-e-nosym 56381152 = 0.939 (−0.009)

The symmetry gate off INSIDE the notebook is not the D49 replay on the final graph: the stack's own
validator shows safe_div_added 3× the base's on its 8 held-out films (e.g. 91 vs 18, 35 vs 16) with
division FP 1 → 7 for TP 3 → 4 — the in-notebook rule runs on the pre-filter graph with a far larger
orphan pool, so the gate was holding back hundreds of false forks per film, not 13. Both nosym
submissions and the nosym+M bundle (56385836) are dead. **Slot 2 falls back to c-j-e-dc199 56347474.**
Lesson (registered): a knob flipped inside the stack must be read on the board before it is trusted;
only post-layers applied to the final graph inherit the bed measurement.

Pending: 56385833 = c-m-j-e-base (M is a post-layer on the final graph, measured exactly as deployed).
Rule stands: read ≥ 0.948 → slot 1 = 56385833 and slot 2 = 56347472 (the 0.948 without M, as the
insurance draw); read ≤ 0.947 → pair stays 56347472 / 56347474.


### v2 of slot 1 (registered 2026-09-21 01:40 UTC, before its read): `c-m-j-e-base` v2

Out-of-fold evaluation of the deployed recipe as a 3-seed ensemble (18 trainings, `d79_mitosis_cv_ens.py`): detector
AUC 0.86–0.95, precision@recall 0.3 = 0.28–0.78 (44b6 0.62); official metric after E+ → J2: θ 0.7 +0.0084, **0.85 +0.0082
(44b6 +0.0027 / 6bba +0.0094; div TP +18 / FP +10)**, 0.9 +0.0066, 0.95 +0.0030. Two changes, neither touching the
mechanism: fp32 inference (v1's bf16 autocast is emulated on a T4 → 34 s/video → the 11-h deadline probably cut the
hidden run's last videos) and θ 0.85 from this out-of-fold CV (dataset version 2 of `yuyizhu/biohub-mitosis-v1`).
**Rule: read ≥ 0.950 → slot 1 = v2's ref (full coverage, out-of-fold θ); read < 0.950 → slot 1 stays 56385833.**
Robustness (bootstrap of 141-film private-like sets with the hidden division density): M gain +0.004 ± 0.0015,
P(≤ 0) ≈ 0; all-44b6-like +0.003 (P ≤ 0: 5%), all-6bba-like +0.007. Inference TTA: no gain out-of-fold, not used.


### v3 of slot 1 (registered 2026-09-22 00:59 UTC, before its read): `c-m-j-e-base` v3 = v2 + D80 fork veto

D80 (`scripts/d80_fork_veto.py`, out-of-fold 3-seed ensemble scores): the stack's own forks are 23 TP / 49 FP on the bed and
geometrically alike (D50); the detector separates them by appearance. Rule: a fork parent scoring < 0.1 whose children both
score < 0.5 (early-fork guard — the metric accepts a fork at the parent's predecessor, and the stack sometimes forks one
frame early) loses the daughter with the shorter forward track. Bed after E+ → J2: M alone +0.0082 → **M + veto +0.0117
(44b6 +0.0050, 6bba +0.0131; division FP −21, TP 0; edge TP +8 / FP −11; 49 forks vetoed among the annotated)**. The veto's
value scales with films (FP forks accrue per film), so its hidden projection is close to the bed's: ≈ +0.002 private.
Dataset `yuyizhu/biohub-mitosis-v1` v4 (theta 0.85, theta_veto 0.1, theta_kid 0.5). Local 4-film check: divisions unchanged.
**READ 12:50 UTC 09-22: 56450653 = 0.956** (+0.006 over v2's 0.950 — the largest single step of the whole lineage; rank 44 of 3,804,
silver line 191 at 0.948). Rule satisfied → **slot 1 = 56450653** until v4/v5 read higher. Attribution, corrected by D89: the veto's public step reads **+0.006** against a bed public-draw projection of +0.0035 ± 0.0015,
and M's own step read **+0.002** against +0.0083 ± 0.0037. Each is ~1.7 sd off in the opposite direction and they cancel: the
**whole lineage** (c-j-e-base 0.948 → v3 0.956) is **+0.008 against the bed's +0.0119 ± 0.0043**, i.e. 0.9 sd *below* projection.
Two public reads cannot split a total between two layers. What the record says is only this: the total is in line with the bed and
on the low side of it — there is no sign of public inflation. (The earlier note claiming the veto beat its projection by 1.5–1.7×
was an over-read of one noisy step and is withdrawn.)
Robustness (D81, `scripts/d81_veto_bootstrap.py`, private-like 141-film sets): v3 − v2 = +0.0035 ± 0.0010, P(≤ 0) = 0.000 in both
embryo compositions; per-film floor −0.0008; hidden-density projection ≈ +0.004 private for the veto (FP forks accrue per film).

### v4 candidate (rule registered 2026-09-22 02:05 UTC, before its bed numbers): the wide-field detector

`work/d79w` = the same recipe on 41 × 41 px crops (RXY 20, 16.9 µm half-width; z ± 4 unchanged), 18 trainings out-of-fold
(`d79_mitosis_cv_ens.py`, log `work/d79w_cv.log`). Detector metrics so far: 6bba→44b6 AUC 0.882 / p@r0.5 0.438 (narrow
0.861 / 0.255), fold 1 0.828 / 0.325 (0.879 / 0.090), fold 2 0.909 / 0.522 (0.870 / 0.214). **Rule: the wide field ships as
v4 only if, at one θ from {0.7, 0.8, 0.85, 0.9} chosen by the bed total with the veto thresholds unchanged (0.1 / 0.5),
M + veto ≥ +0.0127 on the 87 films (current +0.0117 plus 0.001) AND 44b6 ≥ +0.0050 AND 6bba ≥ +0.0131 (neither embryo below
now).** Otherwise the wide field is closed and v3 stays the last slot-1 change. If shipped: crops re-extracted in the cell
(`_M_RZ, _M_RXY = 4, 20`), dataset version 5, `verify_final.py --expect-m` needle updated, one visible run, read ≥ v3's read
required to replace slot 1.

### v4 = wide field: the rule passed (D84, 2026-09-22 03:10 UTC) — `c-m-j-e-base` v4

Out-of-fold 3-seed ensembles on the 87 films after E+ → J2, M (orphan) + veto (0.1 / 0.5) (`scripts/d84_field_compare.py`):

| scores | θ | M alone (all / 44b6 / 6bba) | M + veto (all / 44b6 / 6bba) | div TP / FP (M) |
|---|---|---|---|---|
| narrow 29×29 (v3) | 0.85 | +0.0082 / +0.0027 / +0.0093 | **+0.0117 / +0.0050 / +0.0131** | +18 / +10 |
| wide 41×41 | 0.70 | +0.0105 / +0.0090 / +0.0108 | +0.0143 / +0.0129 / +0.0146 | +23 / +11 |
| wide 41×41 | 0.75 | +0.0101 / +0.0060 / +0.0110 | +0.0139 / +0.0095 / +0.0148 | +22 / +10 |
| **wide 41×41** | **0.80** | +0.0103 / +0.0060 / +0.0112 | **+0.0142 / +0.0095 / +0.0152** | +22 / +8 |
| wide 41×41 | 0.85 | +0.0098 / +0.0060 / +0.0106 | +0.0136 / +0.0095 / +0.0145 | +21 / +8 |
| narrow + wide mean | 0.70 | +0.0097 / +0.0060 / +0.0105 | +0.0134 / +0.0089 / +0.0143 | +21 / +9 |

The wide field clears the registered bar at every θ (≥ +0.0127 total, 44b6 ≥ +0.0050, 6bba ≥ +0.0131); the mean of the two
fields is below the wide field alone and is not used. θ = 0.80: the bed total ties with 0.70 (+0.0142 vs +0.0143, one fork
apart) and the hidden-density valuation registered in D82 (+1 bed TP ≈ +0.0004, −1 bed FP ≈ +0.0002 private) prefers 3
fewer FP forks to 1 more TP; M alone is flat over 0.75–0.85 (+0.0101 / +0.0103 / +0.0098), so θ sits mid-plateau.
Detector metrics (wide vs narrow): 44b6 cross-embryo AUC 0.882 vs 0.861, precision@recall 0.5 0.438 vs 0.255; 6bba
out-of-fold AUC 0.903 vs 0.902, precision@recall 0.5 0.381 vs 0.224.
Deployment: 3 seeds on all 87 films' wide crops (`d79_mitosis_final.py --data work/d79w --out work/mitosis_v2w --theta 0.80`),
dataset `yuyizhu/biohub-mitosis-v1` version 5 (crop [3, 9, 41, 41], theta 0.80, theta_veto 0.1, theta_kid 0.5); the cell
now asserts the dataset's crop against its own field constants (`_M_RZ, _M_RXY = 4, 20`; a mismatch trips the guard and
leaves the stack's rows untouched); `verify_final.py --expect-m wide`. Pushed by `scripts/run_m4.sh`.
**Rule: slot 1 = the highest public read among 56415028 (v2), 56450653 (v3) and v4's ref, ties to the later version;
slot 2 stays 56347472.**
Pushed 03:24 UTC 09-22 as kernel version 4 (`work/run_m4.log`; dataset v5 live at 03:23, crop [3, 9, 41, 41] confirmed by
download); visible run 112 min, **submitted 05:17 UTC as ref 56454028** (read ~14:30 UTC); local 4-film cell run: 37 forks added / 48 stack forks vetoed, all on unannotated nodes (metric unchanged 4/0/1,
edges identical) — in-sample, a run check only. D85 (`scripts/d85_v4_bootstrap.py`, private-like sets): v4 − base
+0.0142 ± 0.0028 (P ≤ 0: 0.000 in both compositions); **v4 − v3 = +0.0025 ± 0.0021, P(≤ 0) = 0.12** (all-44b6-like +0.0043,
P 0.001; all-6bba-like +0.0020, P 0.17); hidden-density projection +0.0023 private. So v4 is the better expectation but not
a certainty over v3 — which is why the read decides between them and slot 2 stays the M-free insurance rather than v3
(v3 and v4 are the same mechanism; the max-of-two pair with v3 would buy ≈ +0.0004 expected, the M-free draw buys cover
against the model risk the bed cannot see).

### v5 candidate (rule registered 2026-09-22 04:00 UTC, before its bed numbers): 5-frame temporal context

`work/d79w5` = the wide field with frames t−2 … t+2 as 5 input channels (`D79_DT=2`; crops 5 × 9 × 41 × 41, 17.6 GB), same
recipe, 18 out-of-fold trainings (`work/d79w5_cv.log`). **Rule: ships as v5 only if, at one θ from {0.7, 0.75, 0.8, 0.85, 0.9}
with the veto thresholds unchanged, M + veto ≥ +0.0152 on the 87 films (v4's +0.0142 plus 0.001) AND 44b6 ≥ +0.0095 AND
6bba ≥ +0.0152 (neither embryo below v4).** Otherwise closed. If shipped: the cell gains a frame-span constant (`_M_DT = 2`),
the dataset config carries crop [5, 9, 41, 41] (asserted by the cell), dataset v6, one visible run, and the same slot-1 rule
(highest public read, ties to the later version).
**Result (06:25 UTC): failed at every θ** — M + veto max +0.0106 (θ 0.70/0.75; 44b6 +0.0067 / +0.0083, 6bba +0.0114 / +0.0111),
below even the narrow field's +0.0117; M alone +0.0078 vs the wide field's +0.0103 (div TP +19 / FP +18 at 0.70 vs +23 / +11).
Detector AUC rose (44b6 0.910 vs 0.882; folds 0.856–0.957) while precision at recall 0.5 fell (44b6 0.289 vs 0.438) — five
input channels with the same 148 positives buy a better ordering of the low-confidence mass and a worse top, and the bed
only uses the top. Closed; v4 (3 frames, wide) stays the last slot-1 change unless a read says otherwise.

### v5 candidate B (rule registered 2026-09-22 06:30 UTC, before its bed numbers): a taller field in z

`work/d79wz` = the wide field with z ± 6 slices (13 slices = ± 9.75 µm, closer to the xy half-width of 16.9 µm; the
current ± 4 = ± 6.5 µm is the narrowest axis of the crop and 9–13 % of true daughters sit more than 4 slices from the parent),
3 frames, `D79_RZ=6 D79_RXY=20`, crops 3 × 13 × 41 × 41. **Same bar as candidate A: ships only if M + veto ≥ +0.0152 AND
44b6 ≥ +0.0095 AND 6bba ≥ +0.0152 at one θ, veto thresholds unchanged.** If shipped: `_M_RZ, _M_RXY = 6, 20`, dataset v6.
**Result (08:15 UTC): passed, at θ 0.70 only** — M + veto +0.0154 (44b6 +0.0101, 6bba +0.0165); θ 0.75 +0.0150, 0.80 +0.0146,
0.85 +0.0147 (below the +0.0152 bar). M alone +0.0107 at 0.70 (div TP +23 / FP +9; v4 +0.0103, +22 / +8) — the detector is
equivalent; the gain is the veto removing 36 stack FP forks instead of 31 (the taller field scores the stack's false forks
lower). D87 paired bootstrap B − v4 = **+0.0012 ± 0.0014, P(≤ 0) = 0.18** (all-44b6-like +0.0006 / 0.05; all-6bba-like
+0.0013 / 0.17); hidden-density projection +0.0015. Marginal, but the bar was registered and met → **shipped as v5**
(3 all-data seeds `work/mitosis_v3wz`, θ 0.70, dataset v6, `--field widez`, `verify_final.py --expect-m widez`, `run_m5.sh`).
Pushed 08:39 UTC as kernel version 5, visible run 118 min, **submitted 10:38 UTC as ref 56462011** (read ~19:40 UTC).
Rule unchanged: slot 1 = the highest public read among v2 / v3 / v4 / v5, ties to the later version; slot 2 stays 56347472.
The detector line closes here for this week: the quota after v5 (~1.4 h) does not allow another run before Saturday.

### AMENDMENT to the slot-1 rule (registered 2026-09-22 14:25 UTC — v4 and v5 both still PENDING, no read of either seen)

D89 (`scripts/d89_split_risk.py`) measured what a public read can and cannot resolve. Public and private are two disjoint
random draws of the same 199 videos (58 / 141), so the bed can simulate both. Paired public-like (58-film) draws of the
differences between our own candidates:

| pair | bed mean | sd of one public draw |
|---|---|---|
| v4 − v3 | +0.0025 | 0.0034 |
| v5 − v3 | +0.0037 | 0.0031 |
| v5 − v4 | +0.0012 | 0.0022 |
| v6 − v5 (θ_v 0.4) | +0.0008 | 0.0007 |

A public gap between two of our own candidates smaller than that sd **is noise**, and picking the larger one is selection
bias — exactly the mechanism that inflates a public score relative to private. The old rule ("slot 1 = highest public read")
does that by construction. **New rule: slot 1 = the candidate with the strongest bed evidence (the later version, whose bed
gain is strictly larger and whose per-embryo gains are not below its predecessor's), UNLESS its public read falls below an
earlier candidate's by more than 2 sd of that pair's public-draw noise, in which case the bed is falsified for that candidate
and the earlier one takes the slot.** Concretely: v5 (or v6) takes slot 1 unless it reads ≥ 0.006 below v3 (2 × 0.0031); v4
takes it over v3 only if v5 is falsified and v4 is not. A read is a veto, never a selector — the same rule the project has used
for every layer. Slot 2 stays 56347472 (no M) — the insurance draw under max-of-two.
Also registered: **v6 gets exactly one read, used as a veto only**; no further candidates are submitted for selection.

### READS 2026-09-23 00:25 UTC — v5 = 0.959 (rank 25 of 3,816); v4 is VOID, the dataset hazard bit

| ref | candidate | read | status |
|---|---|---|---|
| 56462011 | **v5** = widez detector (z ± 6, 41 × 41), θ 0.70, veto 0.1 | **0.959** | clean — nothing was uploaded after its submission |
| 56454028 | v4 = wide detector (z ± 4, 41 × 41), θ 0.80, veto 0.1 | 0.948 | **VOID** — exactly the no-M baseline |
| 56450653 | v3 = narrow detector, θ 0.85, veto 0.1 | 0.956 | suspect (its cell has no crop assert) |
| 56477501 | **v6** = v5 with θ_v 0.4 | pending (submitted 00:26 UTC 09-23) | clean if no dataset is uploaded before it reads |

**v4 read exactly 0.948 = `c-j-e-base` (no M).** That is the signature of the M cell's guard restoring the stack's rows, not of
the wide field failing. The cause is the hazard registered at 13:20 UTC the same day: a kernel mounts the **latest** dataset
version when its container starts, and v4's cell asserts `_m_cfg["crop"] == [3, 9, 41, 41]`; dataset version 6 (widez,
`[3, 13, 41, 41]`) went up at 08:35, after v4 was submitted at 05:17. So v4's hidden rerun started at least three hours after
its submission and mounted the wrong dataset → assert → guard → baseline. Two consequences:
- **A read equal to the no-M baseline is VOID, not a veto.** The mechanism did not run; it says nothing about the candidate.
  Registered as a reading rule.
- v3's cell predates the assert, so a mismatched dataset there would have run wide-trained weights on 29 × 29 crops silently.
  Its 0.956 is still above v2's 0.950, so M did something, but the number is not a clean measurement of the narrow field.
- The assert is what turned a silent corruption into a safe abort. Keep it on every future cell.
**Standing rule, now load-bearing: upload no dataset version while ANY submission is PENDING.**

**Pair now: slot 1 = 56462011 (v5, 0.959), slot 2 = 56347472 (0.948).** v6 takes slot 1 if it reads ≥ 0.9576 (v5's read minus
2 sd of the v6 − v5 public-draw noise, 0.0014); a void read (0.948) leaves v5 in place.

### The 0.959 read against its registered prediction (no sign of public overfitting)

| quantity | registered prediction (bed, public-like 58-film draw) | observed |
|---|---|---|
| v3 − no-M | +0.0119 ± 0.0044 | +0.008 (0.9 sd low) |
| **v5 − no-M** | **+0.0156 ± 0.0049** | **+0.011 (0.9 sd low)** |
| v5 − v3 | +0.0037 ± 0.0031 | +0.003 (on the mean) |

Both absolute steps land slightly *below* the bed, never above — the opposite of an inflated read — and the *difference*
between candidates lands on the predicted mean, which is an out-of-sample confirmation that the bed ranks candidates
correctly (the amendment to the slot-1 rule leans on exactly that). Private-like draws for v5: **+0.0154 ± 0.0030,
P(≤ 0) = 0.000, 5th percentile +0.0097**; public draws are unbiased for private (mean difference +0.0002). Travel test:
35 of 87 films up, 6 down, top-5 films carry 35.8 % of the net gain.

### D93 — the two knobs never swept under the new detector (rules registered 2026-09-23 00:40 UTC, before the numbers)

Both the add threshold and the candidate gate were fixed when the detector was much weaker; the veto is now at 0.4, which
cleans up false forks that a looser setting would add. Neither has ever been swept for the widez detector.

**(a) Add threshold.** Sweep θ ∈ {0.50, 0.55, 0.60, 0.65, 0.70} with θ_v 0.4, θ_kid 0.5, gate unchanged. Ship the θ with the
highest bed total **only if** total ≥ +0.0172 (v6's +0.0162 plus 0.001) **and** 44b6 ≥ +0.0108 **and** 6bba ≥ +0.0173
(neither embryo below v6).
**(b) Candidate gate.** With whatever θ (a) selects, sweep R ∈ {12, 14, 16} µm and the sister window ∈ {(4,16), (3,18), (4,20)}.
Same bar, measured against the winner of (a): ≥ +0.001 on the total and neither embryo below.
Either sweep that misses its bar leaves the knob where it is. One visible run and one read for whatever survives, read as a
veto only.

**Result (00:55 UTC 09-23): both sweeps MISS their bar; nothing changes.**
(a) add threshold at θ_v 0.4: 0.50 → +0.0156, 0.55 → +0.0158, 0.60 → +0.0164, **0.65 → +0.0168 (44b6 +0.0134, 6bba +0.0176)**,
0.70 → +0.0162. The best is 0.65, but the bar was +0.0172 and it lands 0.0004 short; both embryos would have passed. **θ stays
0.70** — the margin was registered before the numbers precisely so that a 0.0004 improvement on 87 films does not get shipped.
(b) candidate gate at θ 0.70 / θ_v 0.4: R = 12 → +0.0162, R = 14 → +0.0155, R = 16 → +0.0152; the sister window (4–16, 3–18,
4–20) changes nothing at all (the R gate and the detector threshold bind first). **Gate stays 12 µm / 4–16 µm.**

### D94 — the missing-edge half of the budget is closed (2026-09-23 00:55 UTC)

Adding a true edge is worth +1/D = +1.44e-5, slightly more than removing a false one, and the bed has 3,261 of them
(`scripts/d94_missing_edges.py`):

| category | count | oracle ΔJ | note |
|---|---|---|---|
| an endpoint has no predicted node within 7 µm | 1,493 (46 %) | +0.0216 | detection — closed by D73–D75 (dark stretches) |
| both ends already committed (a swap) | 988 (30 %) | +0.0143 | median step 9.5 µm, only 18 % within 7 µm |
| one end committed | 701 (21 %) | +0.0102 | a relink, not an add |
| **both matched and both ends free (a plain gap)** | **79 (2.4 %)** | **+0.0011** | only 12 within 7 µm, 78 % at artefact transitions |

The clean, conflict-free pool is **12 edges → +0.0002**, and a third of those sit at artefact transitions. There is nothing to
add. The whole edge lever is therefore the false-edge side (D92), where the pool is 3,150 and the break-even is 52.4 %.



### Operational fixes after the 09-22 incidents

1. **The dataset hazard is now a hard rule** (it voided v4's read): upload no dataset version while any submission is PENDING.
2. **Never let a script own the submission.** `run_m6.sh` was killed when the session ended, so kernel version 6 sat COMPLETE
   on Kaggle for nine hours unsubmitted. From now on the push and the submit are separate steps: push, then check
   `kaggle kernels status` at any later moment and submit by hand with the registered message. Submitted 00:26 UTC as 56477501.
3. **Every M cell keeps the crop assert.** It is what turned a dataset mismatch into a safe abort (guard → baseline) instead of
   silently scoring with mismatched weights, which is what v3's older cell would have done.

### D97 — score the HYPOTHESIS, not the parent (rule registered 2026-09-23 05:45 UTC, before any number)

Every division model so far (D79/D84/D87) is parent-centric: one crop at the parent, asking "is this cell dividing?". The
policy decides something else — "are p, its linked child c and the candidate orphan d2 one division?" — and the two daughters
enter only through a geometric gate (12 µm, sister 4–16 µm). D82 located the remaining loss exactly there: of 105 missed
divisions, **65 have a parent scoring below 0.5**, i.e. the parent's own appearance at the split frame is weak, while a
daughter pair is usually the clear part of the event (two freshly separated bright nuclei).

**Mechanism:** a hypothesis-centric detector. Input = three crops × 2 frames (t, t+1) at the parent, at the linked child and at
the candidate second daughter, 9 × 41 × 41 each → (6, 9, 41, 41), plus the geometry as scalars (sister distance, both steps,
the parent's displacement). Positives = the 148 annotated divisions with their two GT daughters; negatives = the same
candidate hypotheses built at annotated *continuing* parents, plus sampled unmatched ones. Out-of-fold exactly as D79
(5 folds by film in 6bba + 3 seeds on 6bba for 44b6, 3-seed ensembles). It replaces the parent score in the M cell; the D80
fork veto keeps using a parent score, so the widez parent detector stays for the veto.

**Bar: on the bed with the official scorer, after E+ → J2, M(hypothesis) + veto(0.4) must reach ≥ +0.0172 total
(v6's +0.0162 plus 0.001) AND 44b6 ≥ +0.0108 AND 6bba ≥ +0.0173 — neither embryo below v6 — with the artefact-free reading
reported alongside and not below +0.0150.** Miss any of them and the division axis closes for good; v6 stays the candidate.
One visible run and one read for a survivor, read as a veto only, and no dataset upload while any submission is PENDING.

**Result (05:55 UTC 09-23): killed by sample size before training — and it closes the division axis with a number.**
The extraction's first line: 87 films, 11,407 hypotheses, **TRUE 34**, false at annotated parents 3,599, sampled unmatched
7,774. Not 148: a hypothesis only exists where the parent has one child and the second daughter is an **unclaimed orphan**
inside the gate. Of the 148 annotated divisions, 41 are already forked by the stack (not candidates at all), most of the rest
have their second daughter owned by another track (the steal case, measured worse in D82), and the gate removes a few more.
34 positives cannot train anything, and the bar cannot be met.

What that number settles: **the actionable pool under the shipped policy is 34, and v6 already converts 23 of them (68 %).**
The entire remaining headroom on the division axis, at *perfect* precision and with no new false forks, is:

| extra true forks | divJ | score |
|---|---|---|
| +2 (what θ 0.65 actually reaches) | 0.2857 | +0.0012 |
| +5 | 0.3036 | +0.0030 |
| +11 (the whole pool, perfect play) | 0.3393 | +0.0065 |

and a perfect play is not available at any threshold: the θ sweep (D93a) shows each extra true fork arriving with false ones,
which is why θ 0.65 nets +0.0006 on the bed rather than +0.0012. **The division axis is closed.** With the edge axis (D92),
the missing-edge pool (D94), the node-count term (D95) and the rebase/third-seed avenues (D96) all closed, v6 is final.



### v6 read 0.958 — the rule applied, and what the disagreement means (2026-09-23 11:20 UTC)

| ref | candidate | bed (M + veto) | read |
|---|---|---|---|
| 56462011 | v5: widez detector θ 0.70, veto θ_v 0.1 | +0.0154 (44b6 +0.0101 / 6bba +0.0165) | **0.959** |
| 56477501 | v6: same detector, veto θ_v **0.4** | **+0.0162** (44b6 +0.0108 / 6bba +0.0173) | **0.958** |

The bed and the board disagree in sign about the only difference (the veto threshold), by less than the noise of either
instrument: bed +0.0008, read −0.001, public-draw sd for this pair 0.0007, and each read carries ±0.0005 of rounding. The
registered rule (written before both reads) vetoes the bed only on a gap above 2 sd = 0.0014, so **slot 1 stays v6**.
Worth recording as the honest reading: raising θ_v makes the cell veto many more forks at **unmatched** parents, and while
removing such an edge can never cost an edge TP, it can cost a *division* TP through the scorer's predecessor rule — the one
cost channel the bed cannot see, since the bed scores only annotated forks. The read is weak evidence that this channel bites.
Weak, but it is the only instrument that sees it.
**Settled by D100 (12:30 UTC): it does not bite.** Scoring every fork parent on the bed (4,090 nodes, out-of-fold) and
re-running the veto as the cell actually applies it — 916 forks vetoed instead of 61 — gives +0.01606 against the bed's
+0.01619, with division TP unchanged at +23 for every θ_v. v6 still beats v5 by +0.0006 (artefact-free +0.0004), so the
−0.001 public gap is noise. **Slot 1 = 56477501 (v6) confirmed on the honest instrument.**

### D99 — the in-sample bed can still be used, in one direction only (rule registered 2026-09-23 11:25 UTC)

The user has asked to push on the stack's own constants despite D98. The obstruction stands — the stack's model was trained on
all 199 training films, so our bed is in-sample for the confidences these knobs threshold — but the bias has a **known sign**:
logits are inflated on memorised films, so a confidence threshold measured there is pushed **upward** relative to unseen
videos. That gives a usable, one-sided test:

**Rule: sweep `BIOHUB_DET_THRESHOLD` around its 0.965 (runs at 0.955 and 0.975, one anatomy run each on the 87 GT films).
A result may be shipped ONLY if the better direction is DOWNWARD (0.955), i.e. opposite to the in-sample bias — a gain found
in the biased direction is unusable by construction. It must also reach ≥ +0.002 on the bed total with both embryos ≥ +0.001,
and then still take one visible run and one read as a veto.** If 0.975 wins, or if neither clears the bar, the knob stays at
0.965 and D98 stands as written.

**Second arm, registered 2026-09-23 12:45 UTC before its number: `BIOHUB_DUAL_SEED_EDGE_THRESHOLD` 0.48 → 0.44.** Same
one-sided logic (a confidence threshold measured in-sample is pushed upward, so only a downward win is usable) and the same
bar (≥ +0.002 on the bed total, both embryos ≥ +0.001, then one visible run and one read as a veto). Two reasons to prefer
this arm over the detection one if both pass: it is **not** covered by the notebook's configuration-drift guard, and above all
it leaves the node set untouched, so our detector scores, crops and the whole bed stay valid — a detection-threshold change
would invalidate every crop we have extracted and cost about four hours of local rebuild before it could even be integrated.
The arithmetic that makes the direction plausible: admitting one more edge gains +1.44e-5 if it is true and costs −1.31e-5 if
it is false, so **any band whose edges are more than 47.6 % correct pays**, and the 0.44–0.48 band is the model's
moderately-confident edges.

**Result (22:15 UTC 09-23): both arms FAIL; the stack's constants are left alone and D98 stands.**

| arm | total | 44b6 | 6bba | nodes | edges | films up / down | P(sign flips on 141) |
|---|---|---|---|---|---|---|---|
| det 0.965 → 0.955 | **−0.00080** | −0.00359 | −0.00049 | +0.91 % | +0.92 % | 23 / 63 | 0.030 |
| dual-seed edge 0.48 → 0.44 | **−0.00051** | −0.00213 | −0.00010 | +1.18 % | +1.22 % | 32 / 55 | 0.161 |

Both admit about 1 % more nodes and edges and both lose, and both lose **most on 44b6** — the embryo whose
detections are sparser, where extra low-confidence material is least often real. The edge arm is the sharper
lesson: its adjJ barely moves (+0.0003 on 44b6, −0.0002 on 6bba) while its **divJ falls 0.025 on 44b6**,
because the extra edges attach to nodes that the safe-division rules then read as continuing cells, so real
forks get suppressed. The 47.6 % break-even argument was right about the edge term and blind to the division
term it feeds.

Note what this does and does not license. The one-sided rule (D99) exists so that a *gain* in the upward,
in-sample-favoured direction cannot be shipped; a *loss* downward is weaker evidence — it shows 0.955 and 0.44
sit on the low side of the in-sample optimum, not that the out-of-sample optimum is exactly 0.965 / 0.48. What
it does establish is that we have **no evidence for any change**, and the registered bar is FAIL for both. The
constants stay where their author put them; the gold push via the stack's own knobs is closed.





### D102/D103 — the bed's artefact mix is wrong for the target, and what may be done about it (registered 2026-09-24 08:40 UTC)

D102 measured what J2's +0.0078 on the bed is made of: **artefact-light films (< 5 % frozen/jump frames, 29 of 87) give
+0.00136, mid (22 films) +0.00435, heavy (36 films) +0.01376.** The hidden set carries under 2 % artefact frames against the
bed's ~13 %, so J2's hidden value is ≈ +0.0014 — which is exactly the public step it produced. A sweep of J2's five
never-swept constants would therefore be optimising a regime the hidden set barely contains; it is not a gold lever and is
not attempted.

The finding generalises, and that part is actionable: **36 of the bed's 87 films are artefact-heavy and they dominate every
aggregate reading**, while the hidden set lives in the artefact-light regime. M's θ (0.70) and the veto's θ_v (0.4) were both
chosen on the full bed. If their optima differ between the two regimes, they were chosen for the wrong distribution.

This is distribution matching, not slicing for an answer: the hidden artefact rate was measured long before this analysis and
does not depend on which θ wins. The rule is registered before the numbers, and it is deliberately strict because the
artefact-light subset is small (29 films, ~40 divisions):

**Rule: sweep θ ∈ {0.60, 0.65, 0.70, 0.75} × θ_v ∈ {0.1, 0.2, 0.3, 0.4, 0.5} with the DEPLOYED veto (every fork parent
scored, D100's full score map), reporting all / artefact-light / mid / heavy. A change ships only if it beats the current
(0.70 / 0.4) by ≥ +0.002 on the artefact-light subset AND is not worse than it by more than 0.001 on the full bed AND is not
below it on either embryo's artefact-light films.** Anything less is noise on 29 films. If nothing clears it, v6 stands and
this axis closes too.

**Result (2026-09-24 09:30 UTC): the bar PASSES and the change is still NOT shipped, because a standing rule overrides it.**
θ 0.65 / θ_v 0.4 against the current 0.70 / 0.4, deployed veto: artefact-light **+0.00301** (bar +0.002 ✓), full bed
**+0.00065** (bar −0.001 ✓), light 44b6 +0.01449 vs +0.01154 ✓, light 6bba +0.01986 vs +0.01650 ✓. Then D104 asked what
moves:

| | Δ | div TP | div FP | films that move |
|---|---|---|---|---|
| all 87 | +0.00065 | 46 → 48 | 18 → **21** | 5 (2 up, 3 down, 82 unchanged) |
| artefact-light 29 | +0.00301 | 17 → 19 | 6 → **7** | **3** (+0.0536, +0.0235, −0.0024) |

Two independent reasons to refuse it. **(1) The travel test fails.** Two films of 29 carry essentially the whole gain. The
standing rule is explicit — anything shipped must clear the travel test, and the gap-2 decision rejected a candidate whose
top ten samples carried 58.7 % of the net; this is worse. **(2) The +0.003 is a small-denominator artefact.** What actually
changes is **+2 division TP for +3 division FP**. At the hidden density registered in D82 (+1 TP ≈ +0.0004, −1 FP ≈ +0.0002)
that is **+0.0002**, not +0.003. The subset aggregate is inflated because divJ on 29 films has a denominator about six times
smaller than the hidden set's; when a count-level estimate and a small-subset aggregate disagree by 15×, the count-level one
is the one that does not depend on the subset's division density.

The distribution-matching idea was sound — D102 proved the bed's artefact mix is wrong for the target — but applying it by
*slicing* the bed shrinks the division denominator and inflates every division-driven difference. Recorded as a lesson:
**re-weight, never slice, when the term being measured is micro-averaged over a small count.**

**Correction (2026-09-24 10:30 UTC), and what follows from it.** The travel test was the wrong instrument here and the refusal
above rested on it. That rule is for gains spread over samples; this change is **+2 division events**, which can only ever touch
two films, so "two films carry it" was a tautology, not evidence. The honest statement is that two events sit inside Poisson
noise (sd ≈ 1.4) and the difference is **unresolvable**, with the count-level value between +0.0002 (full bed: +2 TP / +3 FP)
and +0.0018 (artefact-light: +2 TP / +1 FP — the extra false forks fall on artefact-heavy films, which the hidden set barely
has). D103's bar was registered before the numbers and it PASSED, so the disciplined action is the one the rule prescribes:
ship it as **an additional candidate**, one visible run, one read used as a veto — not as a replacement for v6.

**v7 = v6 with the add threshold 0.70 → 0.65** is built, verified (`VERIFY OK`, θ and θ_v now build-time constants in the cell,
never from the dataset) and locally checked (44 forks added on the 4 test films against v6's 34, guard ok). It could not be
pushed on 2026-09-24: **the weekly GPU quota is exhausted** by the two anatomy arms. `scripts/run_m7.sh` now retries hourly for
up to 80 attempts, so it can be launched any time and will go through when the quota resets on **Saturday 2026-09-26**; the
read then lands ~09-27, two days inside the deadline.

**D106 weakens v7's case (2026-09-24 12:30 UTC).** The deployed all-data ensemble flags 9–13 % more nodes than the
out-of-fold ensembles at the same number, so the shipped θ = 0.70 is operating at ≈ 0.63 in validated coordinates (and
θ_v = 0.4 at ≈ 0.33). D103's light-regime optimum is θ 0.60–0.65, so **v6 is already inside it** and v7 would move the
effective point to ≈ 0.58, past it. v7's expected gain drops from +0.0018 to ≈ 0. It still goes out on Saturday — the quota is
idle, the read is a veto, and under auto-selection a candidate can only enter the pair by reading well — but it is not
expected to gain, and v6 remains the reference.

**Board, 2026-09-24 12:20 UTC (3,873 teams): rank 31 at 0.959; gold line (rank 17) 0.964, silver (194) 0.950, bronze (388)
0.948.** In two days the gold line moved +0.003 and the silver line +0.002 while we moved 25 → 31. The drift eats the gold
gap (now +0.005, not +0.002); the silver margin is **163 ranks / 0.009**, which at the observed ~8 ranks per day would take
twenty days to close and there are five.

**Selection, now that the account holder is not the team leader.** If nobody ticks, Kaggle auto-selects the two best *public*
scores, which today are **56462011 (v5, 0.959) and 56477501 (v6, 0.958)** — both strong M candidates, so the do-nothing
outcome is max(v5, v6): it loses only the M-free insurance, whose value is tail-only (P(M ≤ 0 on private) = 0.000 over 6,000
draws, and four hidden reads confirm M). The preferred pair remains **56477501 + 56347472**, which needs the team leader to
tick. Under auto-selection an extra candidate can only enter the pair by reading well, so submitting v7 cannot displace
anything by being worse.



### D112 — the edge veto retrained on the regime that matters (rule registered 2026-09-24 14:10 UTC, before its numbers)

D92's model failed its artefact-free bar because it learned to recognise artefact frames (66 % of its useful removals were
there). The hidden set is ~98 % artefact-free, and the bed's artefact-free charged pool is **5,350 edges, 514 false (9.6 %),
oracle +0.0067**; D92's model reaches only ~7 % of that (top 100 at 70 % false, +0.0005). Retrained on artefact-free
transitions only, it cannot use the shortcut and has to learn appearance.

**Rule: same architecture, same out-of-fold scheme as D92 (5 folds by film in 6bba + 3 seeds on 6bba for 44b6), trained only
on charged edges at non-artefact transitions. Priced with the official scorer on the v6 graph, removing only artefact-free
candidates. Ships only if the artefact-free total is ≥ +0.0015 AND neither embryo is negative AND the division TP count does
not fall** (D92 showed edge removals inside daughter lineages cost divisions). Miss any and the edge axis stays closed.

### K953 — rebasing onto the public 0.953 notebook (rule registered 2026-09-25 03:00 UTC, before any bed number)

The silver line jumped 0.950 → 0.953 in one day. The driver is `kunaldesale2408/biohub-cell-tracking` (public LB **0.953**,
163 votes, 235 forks, Apache 2.0): the same Harmonic Fusion lineage as our V30 base plus five additions — a 34 KB
coordinate-refinement head `anvithpothula/biohub-v1284-head-s075` (CC0; frozen-feature regression that moves detected centres
toward truth, trained on 20 training movies, −10.8 % centre error held out by movie), a neighbourhood-flow motion prior for the
re-link, re-admission of discarded detections, a sub-threshold gap filler, and runtime hardening. Its division logic is
unchanged, so M + veto is orthogonal to it; its flow re-link may overlap J2. This is the first reproducible base better than ours
(+0.005 public over V30), and the only route with a gold-sized expected value.

Built: `work/submit_fusion_c-m-j-e-k953` = the 0.953 notebook, base cells untouched (`verify_final.py --base-nb`: 0 removed /
0 added), + E + J2 + M (widez, θ 0.70, θ_v 0.4) + C. The `.pt` head is only ever loaded inside Kaggle, never locally.

**Rule.** Measure on the 87 GT films, official scorer, via an anatomy run of the 0.953 base (`anatomy-k953`, two cells changed)
with our layers applied locally — the mitosis detector re-scored out-of-fold on the new node set (the new base changes nodes).
Compare against **v6 on the same films** (old base → E+ → J2 → M → deployed veto = 0.9364). **Ship the new-base candidate only if
its best layer combination beats v6 by ≥ +0.002 on the bed total AND neither embryo is below v6's AND the artefact-free
reading is not below v6's.** Layers are included only if their marginal value on the new base is ≥ 0 on both embryos. Then one
visible run and one read, used as a veto; slot 1 moves to it only if its read is not below v6's by more than the public noise.

### K953 outcome (2026-09-25 15:45 UTC) — the rule fails; a pair proposal awaits the user's decision

Bed (87 GT films, D118/D121; mitosis detector re-scored out-of-fold on the new node set), against v6 = 0.93638:

| candidate | all | 44b6 | 6bba | artefact-light | light 44b6 | light 6bba | div TP/FP/FN |
|---|---|---|---|---|---|---|---|
| k953 + J2 + M + veto (**no E — the rule-compliant stack**) | +0.01230 | **−0.00121** | +0.01405 | +0.00277 | −0.00413 | +0.00883 | 49/18/102 |
| k953 + E + J2 + M + veto | +0.01242 | −0.00136 | +0.01420 | +0.00289 | −0.00413 | +0.00901 | 49/18/102 |

**Registered rule: FAIL.** Total (≥ +0.002) and artefact-light (not below v6) pass; 44b6 is below v6. The layer clause drops E
(marginal on the new base −0.00015 / −0.00007; after J2 + M still −0.00014 on 44b6). **K953 does not replace v6.**

Why (D119/D120): the 44b6 gap is the new base (base vs base on 44b6 −0.0023), not our layers (+0.0181 on the new base vs +0.0172
on the old). On the hidden-like regime (29 artefact-light films) the new base is flat against the old one (+0.0006); its +0.0151
bed gain is an artefact-film gain. Private-like draws (141 videos, hidden division density, paired, no-E stack): all films
+0.0123 ± 0.0043 (P ≤ 0 = 0.002); **artefact-light +0.0027 ± 0.0033 (P ≤ 0 = 0.21)**; public-like on that pool +0.0028 ± 0.0053.

**PROPOSED — not in force until the user decides (the K953 rule asked whether K953 can REPLACE v6; it did not cover slot 2):
slot 2 = K953 instead of 56347472.** Section 1: the final score is the max of the two slots, so slot 2 should be the
highest-expected, most decorrelated alternative. 56347472 (no M) pays only if M fails on private — D89 prices that at
P = 0.000 (M + veto +0.0162 ± 0.0031 on private-like draws), and the reads 0.948 → 0.958 confirm M on hidden videos. K953 beats
v6 on the hidden-like regime with P ≈ 0.79; with v6 in the other slot the pair cannot score below v6, and
E[max(v6, K953)] − E[v6] ≈ +0.003 against ≈ 0 for the current pair. The only thing given up is the no-M tail, priced at zero.

If approved: push and submit `c-m-j-k953` once — `bash scripts/run_k953.sh > work/run_k953.log 2>&1` in the user's own terminal
(background jobs die with the Claude session); VERIFY OK: 0.953 base untouched + J + M (widez, θ 0.70, θ_v 0.4 baked) + C.
**Veto for its read, registered here before the read exists:** the visible run must show J, M and C applied with guards ok,
and the read must be **> 0.950** (v6 0.958 + 0.0028 projection − 2 × 0.0053 public-like sd). Pass → tick **56477501 + the K953
ref**. Fail → the tick stays 56477501 + 56347472. The read never moves v6 out of the pair and is never compared with v6 to
choose between them. Expected read 0.961–0.964 (light pool at its own / at the bed's embryo mix); public gold line 0.964 on 09-25.

v7 (θ 0.65) is dropped: value ≈ 0 (D106) and ~0.99 correlated with v6; the quota goes to K953.

### D123 — self-audit of the K953 candidate before its push (2026-09-25 17:30 UTC; rule registered before any read)

The user approved the K953 sprint for after the GPU quota reset, with two conditions: audit our own weak points first, and do
nothing that fits the public board. Audit, item by item:

| check | result |
|---|---|
| deployed J → M → C cells, run locally on the new base's 87-film graph (`work/run_k953_e2e.sh`) | **clean**: J guard ok (204 transitions), M guard ok (87 videos, 0 failed, 862 forks added, 623 vetoed), C guard ok (0 flagged); output passes the guard's full format check |
| deployed code path vs the D121 emulation (`scripts/d122_k953_e2e_score.py`) | deployed 0.9562 vs out-of-fold 0.9487 — higher, as the all-data M ensemble is in-sample here (6bba +13 div TP); consistent, not used for any decision |
| deployed mitosis weights = local copy | `yuyizhu/biohub-mitosis-v1` live files (config 482 B, 3 × 3,982,589 B, 09-22) = `work/mitosis_v3wz` |
| third-party datasets unchanged since the anatomy run | pilkwang × 3 (July), `anvithpothula/biohub-v1284-head-s075` (`v1284_head.pt` 33,913 B, 09-20) — the bed describes what will mount |
| hardware | anatomy run, the public notebook and our metadata all `NvidiaTeslaT4` = two T4 shards |
| the base's configuration-drift guard | covers 6 detector/ILP keys only; the repair deadline is not one of them |
| **the base's repair deadline** | **FOUND**: at `BIOHUB_REPAIR_DEADLINE_S` = 27,000 s every dataset whose post-processing starts later loses motion relink, gap close, gap-2 recovery, safe divisions and line-fit smoothing. Timed on the anatomy log (setup 242–640 s, phase 1 121 s/film on two shards, phase 2 38.5 s/film) and the public notebook's visible log (135 s / 51 s per video), 199 hidden videos hit it after 51–134 of them: **33–74 % of the hidden set (≈ 70 % at the anatomy rate) would be processed in a mode the bed never measured** (the anatomy run, 87 films, never reached it). |

**Fix (a runtime constant, not tuned on any score): `c-m-j-k953-dl9`** = `c-m-j-k953` with that one line 27,000 → 32,400 s
(`scripts/build_fusion_dl.py`; `verify_final.py --expect deadline9` admits exactly that one base line; VERIFY OK). Expected
full processing ends at 8.1–9.3 h; if slower, the degrade path still switches on at 9 h, so the base ends ≤ ~9.4 h and our
layers (≈ 1–1.2 h expected; J ≤ 90 min budget, M 11 h deadline, C ≤ 1 h) finish ≈ 10.2–10.6 h, inside the 12 h limit. With
it the hidden run is processed the way the bed measured it.

**Registered (before any read):** the K953 ticket is `c-m-j-k953-dl9`, pushed by `bash scripts/run_k953.sh` (the user's
terminal, after the quota reset). The script submits only if the visible run's log shows `J guard: ok`, `M guard: ok`,
`C guard: ok` and no `guard: FAILED`. If dl9's hidden run ERRORS (no score — e.g. the 12 h limit), submit the verbatim-deadline
`c-m-j-k953` next (`bash scripts/run_k953.sh c-m-j-k953`); the choice between them is by completion only, never by score.
Read > 0.950 → the pair becomes **56477501 + the K953 ref**; otherwise it stays 56477501 + 56347472. No dataset version is
uploaded while it is pending.

**D123 submission record (09-26 02:37 UTC):** `c-m-j-k953-dl9` v1 → **56567153**. 09-25 13:45 UTC the team also has an
unscored submission 56552077 (no message) — almost certainly the teammate submitting the anatomy-k953 measurement notebook
(it tracks the 87 training films, so it cannot score); irrelevant to the pair.

### D124 — M / veto thresholds on the NEW base (rule registered 2026-09-26 02:55 UTC, before any number)

θ 0.70 / θ_v 0.4 were chosen on the old base's graph. Sweep θ ∈ {0.60, 0.65, 0.70, 0.75, 0.80} × θ_v ∈ {0.3, 0.4, 0.5, 0.6}
on the K953 J2 graph with the out-of-fold widez scores (`work/k953_noE/mscores_J.parquet`). **Count-level bar (D103's lesson:
never slice): a setting replaces (0.70, 0.4) only if ΔTP × 0.0004 − ΔFP × 0.0002 ≥ +0.002 at the hidden density, division TP
does not fall on either embryo, and the full-bed official total is not lower.** Otherwise nothing changes. A pass would be a
new K953 build submitted only after 56567153's read (no dataset upload is involved: thresholds are build-time constants).

**Result (03:05 UTC): FAIL — thresholds stay 0.70 / 0.4.** Best is θ 0.65 / θ_v 0.4: div +3 TP / +5 FP = +0.0002 by count
(bed total +0.0008), far below +0.002; θ_v 0.4 = 0.5 = 0.6 exactly on the new base. `work/d124_thresholds.csv`.

### D125 — is the base's degraded mode better or worse than full processing? (rule registered 2026-09-26 03:15 UTC, before any number)

dl9 rests on an argument: the bed measured FULL processing, so the ticket should run full processing. The public 0.953 itself
was produced with ~70 % of the hidden videos in the degraded mode, which the bed has never seen. Measurement (run on OUR quota after the 09-26 reset: kernel `yuyizhu/biohub-fusion-anatomy-k953-dl0`, chain
`work/run_d125.sh` → `scripts/d125_k953_dl0.py`; the same notebook as `work/handover_k953_dl0.zip`: the anatomy notebook with the repair deadline 27000 → 0, one line, verified; must NOT be
submitted): the 87 films all in degraded mode → J2 → M (out-of-fold, re-scored on its node set) → veto, against the full-mode
stack of D121 (k953 + J2 + M = 0.94868). **Rule: if degraded ≥ full + 0.002 on the bed total AND neither embryo is below full
AND artefact-light is not below full, the K953 ticket becomes a deadline-0 build (`c-m-j-k953-dl0`, submitted after
56567153's read, veto-only read). Otherwise dl9 stays and the number is recorded as the measured value of full processing.**

**Result (09-26 08:58 UTC): FAIL — dl9 stays, and the reason it exists is now measured.** Degraded − full, 87 GT films:
base alone all −0.0114 / 44b6 −0.0268 / 6bba −0.0100 / artefact-light **−0.0306** (the base emits no forks at all in degraded
mode: div 0/0/151); full stack (+ J2 + M + veto) all −0.0028 / **44b6 −0.0232** / 6bba −0.0003 / artefact-light **−0.0154**
(M recovers the divisions — 48 vs 49 TP — but gap closing and relinking are lost). Private-like on the light pool:
**−0.0155 ± 0.0038, P(≤ 0) = 1.000.** Every hidden video the base degrades costs ~0.015–0.03; the 9 h deadline was the right
fix. (Cross-check: the public 0.953 = V30 + 0.005 is only consistent with FEW degraded videos in that notebook's hidden run —
my 33–74 % runtime extrapolation was probably pessimistic, which also means dl9's timeout risk is low.) `work/d125_k953_dl0.csv`.
The teammate handover `work/handover_k953_dl0.zip` is obsolete — do not send it.

### D130 — the bed was only the division films: measure the other 112 (rule registered 2026-09-26 13:20 UTC, before any number)

Found in the detail pass: all 199 training films have GT, but the bed has always been the 87 films WITH divisions
(`work/d130_gt_census.csv`: 87 films, 151 divisions; the other 112 — 50 × 44b6, 62 × 6bba, 62,817 GT edges — have none).
If the hidden set mirrors training, more than half its videos have no division, and there every fork our graph keeps at an
annotated cell (base fork surviving the veto, or an M add) is a pure division FP the bed never counted. θ 0.70 / θ_v 0.4 were
therefore tuned on a population biased toward true forks.

Measurement: anatomy of the dl9 base on the 112 no-division films (our quota, `yuyizhu/biohub-fusion-anatomy-k953-nd112`,
the measured anatomy notebook with only its film list changed; NEVER submitted), J2 locally, M scored with the deployed
all-data ensemble (it never trained on these films, so the scores are out-of-sample there), the 87 division films as in D121.
**Rule: sweep θ ∈ {0.70, 0.75, 0.80, 0.85, 0.90} × θ_v ∈ {0.4, 0.5, 0.6, 0.7} (θ_v ≤ θ) and score all 199 films pooled — the
metric's own aggregation on the whole training population, so no slice. A setting replaces (0.70, 0.4) only if the 199-film
score is ≥ +0.0015 above it AND neither embryo's 199-film score is lower AND division TP on the 87 films falls by at most 1.**
A pass → one K953-dl9 build with those two build-time constants, submitted as a new ticket (veto-only read > 0.960, i.e. the
dl9 read minus 2 × the ±0.003 same-base public-draw sd); the pair would then be the new ref + 56477501 only if its bed gain holds.
Otherwise nothing changes.

**Result (09-27 04:40 UTC): FAIL — thresholds stay 0.70 / 0.4.** The blind spot was real but the shipped setting already
handles it: on the 112 no-division films the base keeps 26 forks at annotated cells (all false); after M 0.70 + veto 0.4 only
9 remain (M adds almost none there with the deployed ensemble; the veto removes 17). 199-film pooled 0.94876 (div 49/27/102);
best alternative θ 0.80 / θ_v 0.4 = +0.00008; every stricter θ loses true forks. All 112 films fully processed (run_stats:
deadline_degraded 0, last film at 17,709 s). **D130b: θ_kid 0.7 +0.00006, off −0.00167 (−4 TP) → stays 0.5.**

### D130b — the veto's early-fork exception on the 199 films (rule registered 2026-09-26 15:55 UTC, before any D130 number)

The veto keeps a fork when a child itself scores ≥ θ_kid = 0.5 as a dividing parent (an "early fork", D80) — a protection
designed and validated on the 87 division films only; on the 112 no-division films it can only protect false forks.
**Rule: at the (θ, θ_v) that D130 selects (its winner, or 0.70 / 0.4 if D130 fails), compare θ_kid ∈ {0.5, 0.7, off} on the
199 films pooled; switch only if ≥ +0.0010 over θ_kid 0.5 there, neither embryo lower, division TP on the 87 falls by ≤ 1.**
(Smaller bar than D130 because it is one coordinate of an already-selected setting; both bars are pooled over all 199 films.)

### D134 — E re-checked on the 199 films (rule registered 2026-09-27 03:40 UTC, before any number)

E was dropped from K953 by the layer clause on the 87 division films only (marginal −0.00015 on 44b6, −0.00007 on 6bba: noise
around zero). The 112 no-division films (50 × 44b6) were never measured. **Same clause, right population: at the setting D130 /
D130b select, compute E's marginal (base → E → J2 → M → veto vs base → J2 → M → veto) pooled over the 199 films per embryo.
E is re-admitted only if ≥ 0 on BOTH embryos AND ≥ +0.0003 on the 199-film total** (the floor keeps a noise-level layer out
of a new submission on its own; E rides along only if a D130 change is being submitted anyway).

**Result (09-27 05:30 UTC): E stays out** (all199 +0.00011, 44b6 −0.00001, 6bba +0.00014). D132: C has no false alarm on the
112 unseen films; J2 is +0.0067 there. **No new submission: the pair stays 56567153 + 56477501.**

### D149 — the base rounds away its own refined coordinates (rule registered 2026-09-28 01:40 UTC, before any number)

Found in the log/detail pass: the V1284 patch deliberately keeps the refined detector coordinates as floats "through
association and graph output" (cell 4), but the final CSV writer (cell 5, `int(round(float(node["z"])))` etc.) rounds every node
to an integer voxel — z steps are 1.625 µm. The live dl9 output is 100 % integer (checked); the official parser reads floats
(Float64). D148: adding rounding-sized noise (±0.5 voxel) costs −0.0045 on the 199 films, so the rounding already applied is
a loss of that order if the internal floats are more accurate than their rounding.
**Estimate (local, no new run):** restore the float coordinates of detection-derived nodes from each film's `edge_cache/*.npz`
(`coords`, and `admitted` for re-admitted detections) where they round to the output node uniquely; other nodes stay integer;
same edges (the dl9 stack, deployed M). **Rule: build `c-m-j-k953-dl9f` (the writer emits floats, `max(0, float(...))`, one
line group in cell 5) only if the 199-film gain is ≥ +0.0015 AND neither embryo is lower.** It is then pushed, gated and
submitted; its read must be ≥ 0.963 (dl9's 0.966 − 0.003: a Kaggle-side integer cast would show as a clear drop). Pass →
the pair becomes **dl9f + 56477501** (dl9f replaces dl9; v6 stays as the different-base floor). Otherwise nothing changes.

**D149 local estimate (02:00 UTC): INCONCLUSIVE** — only 13.2 % of output nodes map uniquely to a cached pre-ILP float, and
restoring those costs −0.0005: the output positions are later than the cache (dual-seed fusion, then line-fit smoothing via
`np.polyfit` over neighbouring frames — cell 5), so the cache cannot stand in for the final floats. The base's own output guard
only checks z/y/x ≥ 0 (no integer check).
**D149b (rule registered 02:15 UTC, before any number):** anatomy of the base on the 87 division films with ONLY the writer
changed (`max(0, int(round(float(node[k]))))` → `max(0.0, float(node[k]))`, three lines), our quota, never submitted; J2
locally; M re-scored out-of-fold on the float graph; `m_deployed` 0.70 / 0.4 / 0.5; against the integer dl9 stack computed
the same way on the same films. **Bar: ≥ +0.0015 pooled over the 87 films AND neither embryo lower AND the 29 artefact-light
films not lower.** Pass → build `c-m-j-k953-dl9f` (the same three lines on top of dl9, emitting floats ROUNDED TO 3 DECIMALS — no e-notation,
CSV ×1.1 instead of ×1.4), push, gate, submit with the user's
go-ahead; read ≥ 0.963 → the pair becomes dl9f + 56477501 (the leader re-ticks). Otherwise nothing changes.
**D149b RESULT (09-28 06:46 UTC): the bar PASSES by the letter, the hidden-like signal is null.** 87 films integer 0.94868 →
float 0.95156 (+0.00288; 44b6 +0.00332, 6bba +0.00294) but the 29 artefact-light films +0.00006 (edge TP −2 / FP −3 / FN +2).
The gain sits in artefact films (mid: TP +28 / FP −78, heavy: TP +7 / FP −28; the only division change is one mid film) —
float positions sharpen J2's shift-compensated matching at jump transitions. Scaled to the hidden set's < 2 % artefact frames
the expected gain is ~+0.0002–0.0003, below any read. Per the rule, the user decides; the recommendation is NOT to replace
the verified 0.966 ticket for it (unobservable parser, last-day re-tick).
**Caveat (review 09-28):** the ≥ 0.963 read gate only catches HARM (e.g. a Kaggle-side truncation); it cannot tell "floats were
scored" from "Kaggle cast them back to integers" (both read ≈ 0.966). Our only local source for Float64 parsing is the
organizers' converter `external/scorer/scripts/csv_to_geffs.py`; the scoring harness itself is not observable.

### Why no further candidate is built (2026-09-23 11:15 UTC)

Every axis now has a priced ceiling rather than an opinion: divisions +0.0006 realistic (34 actionable events, 23 taken,
D97), edges +0.0004 artefact-free (D92), missing edges +0.0002 (D94), node count +0.00002 (D95), rebase and a third seed 0
(D96). The one untried capability — sweeping the stack's own ~50 in-notebook constants on our GT bed — is barred by the
instrument, not the budget: the stack's model was trained on all 199 training films, so the bed is in-sample for the very
confidences those knobs threshold (D98). The only unbiased instrument for them is the public 58 at ±0.005, and choosing on it
is the public overfitting these rules exist to prevent. **v6 is final; the remaining work is the tick.**

### Shake risk of standing on someone else's model — decomposed and priced (2026-09-23 05:30 UTC)

Three channels, two of them measured:

1. **Split noise** (58 public / 141 private, one random split of the same 199 videos, same two embryos). For our layers,
   public − private = **+0.0002 ± 0.0052** (D89, 6,000 draws each). Unbiased; not a shake source.
2. **The block's constants fitted to the public 58** — the classic risk of inheriting someone's LB-tuned notebook. Measured
   head-on (D76): tuned minus de-tuned on the 87 GT **training** films, which the tuners never saw = **+0.00085**, positive on
   both embryos (44b6 +0.0038, 17 films better / 4 worse; 6bba +0.0005, 32/32). They generalize, so they are real rather than
   public overfit. Per-film sd of a knob-type difference is 0.0053 → SE 0.00044 over 141 videos, so a public difference of this
   kind does not flip sign on private (P ≈ 0.000). This is why the de-tuned shakeup hedge was dropped: its E[private] ≤ 0.
3. **The two public checkpoints themselves** — trained on all 199 training films with no honest fold. If they generalize worse
   to the hidden 199, our score falls. **This channel cannot be measured by us and cannot be hedged**, but it is shared with
   roughly 300 teams in the 0.947–0.959 range: a shift common to the field moves our score, not our rank against them.

What the pair insures, and what it does not:
- Slot 2 (56347472, no M) insures against **our** mechanism failing on private — it pins us at the base level.
- Neither slot insures against **the base** failing, because both stand on it. The only alternatives are our own DoG pipeline
  (0.879 — it would only help if the base collapsed by 0.08) or another public notebook at 0.948, which runs the **same two
  checkpoints** and so hedges the post-processing code, not the model. Since the checkpoints are the one unhedgeable thing and
  nothing available decorrelates them, **there is no hedge to buy; the pair stays as it is.**

Distance to the line: silver is 0.948, we are 0.959, and the gap is our own layers at private-like **+0.0154 ± 0.0030,
P(≤ 0) = 0.000, 5th percentile +0.0097**. Losing silver needs the layers to go 5 sd negative while the base holds for the ~170
teams below us. The shake that actually bit us was operational, not statistical (v4 returning the baseline because a dataset
version changed under a queued rerun) — that class is now closed by the no-upload-while-pending rule and the crop assert.

### METRIC CORRECTION (2026-09-22 15:00 UTC) — "an edge with an unmatched endpoint is free" was WRONG

`tracking_cellmot/metrics.py::_evaluate_matched_graph`: `pred_valid = out_valid(source) OR in_valid(target)`, where
`out_valid(p)` = p matched a GT node that **has an outgoing GT edge** and `in_valid(p)` = p matched a GT node that **has an
incoming GT edge**; unmatched nodes get False. `edge_fp = pred_valid.sum() − edge_tp`. So an edge is charged when *either*
endpoint is an annotated cell whose GT track continues in that direction — not only when both endpoints match. The registered
belief ("edges with an unmatched endpoint are unlabelled / free") was too generous; the correct statement is that an edge is
free only when neither endpoint is an annotated cell with a GT edge on that side. Verified: the exact rule reproduces the
official counts on the bed to the unit (62,805 TP + 3,150 FP = 65,955 valid).
What survives unchanged: a predicted edge can only be a TP when **both** endpoints match, so **removing an edge whose source is
unmatched can never cost an edge TP** — the D88 argument for raising θ_v holds (its only invisible cost channel is a division
TP whose parent side matched the fork's predecessor, a narrow case).

### D92 — a learned veto on the stack's false edges (rule registered 2026-09-22 15:05 UTC, before its numbers)

Why this is the last lever with the right arithmetic. On the bed (E+ → J2): TP 62,805 / FP 3,150 / FN 3,261, D = 69,216.
Removing one FP raises the edge Jaccard by TP/(D(D−1)) = +1.31e-5; removing one TP lowers it by 1/D = −1.44e-5 (the GT edge
becomes an FN). **A veto pays as soon as more than 52.4 % of what it removes is false.** The oracle is +0.041.

Model-free rankings (D90, `scripts/d90_edge_census.py`) all fall just short: consensus-motion residual reaches 46.8 % FP in its
top 250, step 29 %, assignment margins 31–32 %, density 24 % — against a 4.8 % base rate, i.e. a 10× lift that is still under
the line. Relinking instead of removing (D91, `scripts/d91_relink_room.py`) is bounded: of 1,573 source-side false edges, 83 %
have their correct target present in the graph, but 76 % of those targets are already claimed (and 95 % of the claiming edges
are themselves false — the mislinks are permutations, not gaps); only 182 correct targets are free, at t+1 and within 7 µm,
worth **+0.005 as an oracle**. So the pool is real but no hand rule reaches it.

The prefilter that makes a model affordable: keep only edges with consensus residual ≥ 2.0 µm — 10.6 % of valid edges, holding
34.8 % of all false edges at a 15.7 % false share (oracle +0.0144). A classifier then needs a 3.3× lift inside that pool, not
11× over the raw population.

**Rule: build a crop-pair classifier (4 × 9 × 41 × 41 voxels: frames t and t+1 at the source and at the target, plus the
geometric features as scalars), trained on the bed's labelled edges with the same out-of-fold scheme as D79 (5 folds by film
in 6bba + 3 seeds trained on 6bba for 44b6, 3-seed ensembles). It ships only if, at one operating point chosen on the bed,
the OFFICIAL scorer shows total ≥ +0.002 AND the artefact-free reading ≥ +0.0015 AND both embryos ≥ +0.001.** The artefact-free
requirement is not optional: 27.9 % of the bed's false edges sit at frozen/jump transitions, which are under 2 % of the hidden
set, so a gain concentrated there would not travel. If the bar is missed, the edge axis closes and v6 is the last candidate.

**Result (01:35 UTC 09-23): the bar is MISSED; the edge axis is closed.** The model works as a classifier — out-of-fold AUC
0.9097 on the charged edges, and its top 800 are 70 % false against a 52.4 % break-even and a 15.7 % base rate, where the best
model-free ranking reached 47 %. Priced with the official scorer on the v6 graph (`scripts/d92_edge_apply.py --with-m`):

| operating point | all | 44b6 | 6bba | edges removed | edge TP / FP | div TP |
|---|---|---|---|---|---|---|
| keepfork @ 0.2 | **+0.0027** | +0.0003 | +0.0030 | 9,059 | −49 / −259 | 0 |
| keepfork @ 0.3 | +0.0022 | −0.0002 | +0.0023 | 18,268 | −127 / −417 | −2 |
| **keepfork, artefact-free @ 0.2** | **+0.0004** | −0.0002 | +0.0005 | 2,129 | −17 / −50 | 0 |
| plain, artefact-free @ 0.3 | −0.0016 | −0.0008 | −0.0018 | 5,999 | −53 / −99 | −3 |

The total clears +0.002 but **44b6 gives +0.0003 (bar +0.001) and the artefact-free reading gives +0.0004 (bar +0.0015)**. The
diagnosis is exact: of the 2,271 false edges away from frozen/jump transitions the model finds 50 at 74 % precision — precise
but a tiny pool — while nearly all of its useful removals are at artefact frames, which are 13 % of the bed and under 2 % of
the hidden set. It has learned to recognise artefact frames, not to judge a link by appearance. The arithmetic and the scorer
agree to the unit (260 FP × 1.31e-5 − 50 TP × 1.44e-5 = +0.0027), and at the wider thresholds the division term pays for it
(removing edges inside daughter lineages costs division TPs: −3 TP = −0.0021).

**Closed.** v6 (56477501) is the last slot-1 candidate. Nothing further is submitted for selection.



### D88 — the veto threshold sweep (rule registered 2026-09-22 13:10 UTC, before its numbers)

Why now (the reason is structural, not a read — see the D89 correction above: one public step cannot be attributed to one
layer): the bed scores only annotated fork parents (+ a 3 % sample) while the cell vetoes every fork, so the asymmetry is the
right way round for raising the threshold: **the bed sees the whole cost and only part of the benefit.** A veto costs the metric only when it
lands on a fork the scorer would have accepted (a TP at an annotated division) — all 151 GT divisions of the 87 films are on
the bed — while its benefit at unmatched parents (cross-component and malformed forks, which the scorer charges as FP without
needing a matched parent) is invisible there. Edges removed at unmatched parents are unlabelled, i.e. free.

**Rule: sweep θ_v ∈ {0.1, 0.2, 0.3, 0.4, 0.5} × θ_kid ∈ {0.5, 0.7} on the bed with the deployed score set. Ship the largest
θ_v whose division TP loss is 0 and whose bed total is not below the current setting's (θ_v 0.1 / θ_kid 0.5) by more than
0.0005.** If no θ_v above 0.1 satisfies both, the current setting stands and this axis closes. The choice is made on TP loss
and bed total only — never on a public read, and the resulting candidate keeps the same slot-1 rule (highest read, ties to
the later version).

**Result (13:20 UTC 09-22, v5 score set, M θ 0.70):** θ_kid makes no difference at any θ_v (0.5 and 0.7 identical — the kid
guard never binds above 0.1). Division TP stays +23 through θ_v 0.4 and falls to +22 at 0.5; the bed total rises to θ_v 0.4:

| θ_v | bed total | 44b6 / 6bba | div TP / FP | forks vetoed | vs current |
|---|---|---|---|---|---|
| 0.1 (v3–v5) | +0.01542 | +0.0101 / +0.0165 | +23 / −27 | 54 | — |
| 0.2 | +0.01587 | +0.0101 / +0.0171 | +23 / −30 | 57 | +0.00045 |
| 0.3 | +0.01605 | +0.0101 / +0.0173 | +23 / −31 | 58 | +0.00063 |
| **0.4** | **+0.01619** | **+0.0108 / +0.0173** | **+23 / −32** | **61** | **+0.00077** |
| 0.5 | +0.01558 | +0.0071 / +0.0173 | +22 / −32 | 62 | +0.00016 |

**θ_v = 0.4 ships** (largest θ_v with TP loss 0; bed total above the current, both embryos above). By the same asymmetry its
hidden value is 1.5–1.7× the visible +0.00077, plus the vetoes the bed cannot see. θ_kid stays 0.5.

### Standing rule added 2026-09-22 13:20 UTC: knobs live in the notebook, never in the dataset

A kernel resolves `yuyizhu/biohub-mitosis-v1` to its **latest** version when its container starts, so uploading a dataset
version while a submission's hidden rerun is queued could change what that rerun computes. The three 09-22 uploads were safe
(dataset v5 at 03:23 vs v3's rerun started ~02:41; v6 at 08:35 vs v4's ~05:17; nothing uploaded after v5's 10:38) and the read
confirms it (v3 = 0.956 is the narrow-field number, not a guard-restore 0.948). From now on **every tunable is a build-time
constant in the cell** (`--theta-v`, `--field`), checked by `verify_final.py --expect-theta-v`; the dataset carries weights
only. Never upload a dataset version while any submission is PENDING.

### D82 — the missed divisions after M + veto (2026-09-22 02:00 UTC)

`scripts/d82_fn_census.py` (out-of-fold scores, E+ → J2 → M 0.85 → veto): 151 GT divisions on the 87 films, TP 41, FN 110;
107 FN parents are matched. Parent detector score < 0.5 in 65 (the recall limit), 0.5–0.85 in 19, ≥ 0.85 in 23. Of the 23
high-scoring misses: 10 have the second daughter owned by another track q (never a duplicate of the parent — q sits where the
daughter is, > 6 µm from the parent, unannotated in 47/48 cases), 1 orphan case fails the geometry, the rest lack a detected
second daughter at t+1 (40 one-daughter cases; only 6 have an orphan grandchild at t+2 → the late-fork pool is ≤ 2 TP).
Steal re-measured with the 3-seed ensemble (`d79_mitosis_apply.py --policies steal_any,steal_still,steal_only`): at θ 0.85
+4 TP for +43 FP over the orphan policy (+0.0061 vs +0.0082), worse at every θ — closed for good; the orphan constraint is
the second filter that makes M precise. What is left in the division term is detector recall (65 parents under 0.5), i.e.
a better detector, not a better policy.

## Private-set exposure of every shipped layer (87 GT films, per-film score deltas; 2026-09-20)

| layer | mean | sd | worst film | films < −0.001 | films < −0.003 | 44b6 / 6bba mean |
|---|---|---|---|---|---|---|
| E+ vs base | +0.0008 | 0.0022 | −0.0033 | 3 | 1 | +0.0008 / +0.0008 |
| J2 given E+ | +0.0085 | 0.0144 | **0.0000 (never negative)** | 0 | 0 | +0.0081 / +0.0086 |
| H given E+J2 (slot-2 bundle only) | +0.0008 | 0.0030 | −0.0026 | 5 | 0 | +0.0012 / +0.0006 |
| nosym vs base (slot-2 only; D49 replay) | +0.0034 per film; **+0.0018 aggregate** (micro-averaged divJ) | 0.022 | −0.051 | 18 | 9 | +0.0033 / +0.0035 |

Per-film swings of nosym are an artefact of per-film division counts (one fork moves a film's own divJ a lot); the official score micro-averages TP/FP/FN over videos, so the aggregate (+0.0018 here, +0.0005 on the hidden mix) is what the private set pays. Nothing shipped in slot 1 has a per-film tail beyond −0.0033; J2 cannot lose on any film. Guards restore the stack's rows on any exception; C replaces only empty/half-empty videos.

## 2. Before every push of a final

```bash
.venv/Scripts/python.exe scripts/verify_final.py --name <stem> --expect nosweep[,dc199][,detune] [--expect-e] [--expect-c]
```
Must print `VERIFY OK`. It lists every changed line against the verbatim V30
base (sha e378e723ff30c3be), checks the E/C cells carry the guard and inline
the current source, C's mode is `catastrophe`, and the datasets are attached.

## 3. Submission messages

Each submission's message states: what it is, the base ref, the registered
reading rule. Nothing composed after the number exists.

## 4. On 2026-09-24 (and again on 09-28/29)

1. `kaggle competitions submissions biohub-cell-tracking-during-development` — find the two refs from the table in **§0**:
   **56567153** ("Biohub fusion c-m-j-k953-dl9 - Version 1", 0.966) and **56477501** ("Biohub fusion c-m-j-e-base - Version 6", 0.958).
2. On the competition's *My Submissions* page tick exactly those two ("Use for Final Score"). Do NOT tick 56347472 / 56347474 /
   56552077 (§1 and the older headings below are HISTORY).
3. Confirm the two ticked rows are **56567153 + 56477501** (the §0 table), not the highest public scores and not any older table.
4. Record in `docs/EDA_FINDINGS.md`: date, the two refs, who ticked.

## 5. Withdrawn

- DoG pair 56130180 / 56130186 (our own pipeline, 0.879): worse than the stack on every one of 87 GT films measured; no longer a fallback.
- Knob variants diverge40/45, det096, sec025, stack3: read, not shipped.
- Full-mode C (56241136): false alarms on 6/87 GT films; superseded by catastrophe mode.
