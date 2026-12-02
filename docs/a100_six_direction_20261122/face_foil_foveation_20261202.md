# Query-conditioned focal evidence and competing descriptions

The frozen teacher's new focus and competing-description arm does not meet the promotion criteria. Compared with the established view and Yes/No question, the six-direction mean change in ranking accuracy is +2.44 percentage points (95% paired interval −10.16 to +14.21). Only C1 and C6 improve. Across all mixed pairs, ranking falls from 85.5/95 to 77/95. Holding the parent prediction count fixed gives 154 GT hits in 278 output rows, down from 161. At a score above 0.5, the joint arm removes 27 false positives and loses 11 true positives. The full 148-unit tracking result remains 43.660153 HOTA, +5.079 over the strongest same-paid control and −1.265 below the strongest full-budget control.

## Scope and controls

There are 48 distinct query–frame pairs per direction, totaling 288 pairs from 78 direction–videos. Each pair contains two real candidates and is processed by all five arms. The original paid clock, frozen source margins, and past-only parent membership determine the sample. Earlier probe addresses were excluded. The sealed simulation is a DEV sample and uses the independent fixed-candidate matching convention. It has 95 pairs with exactly one matching candidate. Ranking gives half credit to equal scores, and the count-matched top-k uses the fixed parent count among the two candidates. Both positives and negatives are included in candidate Brier. Dance uses video clusters and SportsMOT uses original recordings. The macro interval uses the existing target-stratified paired bootstrap with 2,000 draws and seed 0, including the four available KITTI videos. KITTI direction results are shown as point estimates.

| Direction | Videos | Mixed pairs | Original Yes/No | Focus Yes/No | Original + competing description | Focus + competing description | Wrong area + competing description | Focus + description Δ, pp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C1 | 23 | 8 | 6 | 7 | 6 | 7 | 7 | +12.50 |
| C2 | 4 | 13 | 13 | 10 | 9 | 9 | 9 | −30.77 |
| C3 | 12 | 26 | 23.5 | 23 | 22 | 22 | 22 | −5.77 |
| C4 | 12 | 25 | 23 | 23.5 | 19 | 21 | 20 | −8.00 |
| C5 | 4 | 20 | 19 | 18.5 | 16 | 15 | 14 | −20.00 |
| C6 | 23 | 3 | 1 | 1 | 3 | 3 | 2 | +66.67 |
| Pooled | 78 | 95 | 85.5 | 83 | 75 | 77 | 74 | −8.95 |

C6's macro influence comes from changing two of three mixed pairs. C2's correct- and wrong-area answers tie in the aggregate. On the families used to choose the physical intervention, C2 motion remains 3/3 and C5 motion drops from 4/5 to 3/5. For side expressions, C2 drops from 6/6 to 2/6 and C5 from 8/8 to 7/8. All 48 earlier RGB views across the two KITTI directions are exactly two frames, or 0.2 seconds, before the query frame. The result therefore tests a short temporal observation.

| Arm | Fixed-count GT hits / 278 | True positives / 207 | False positives / 369 | Positive Brier | Negative Brier | Overall Brier | Rank Δ macro, pp (95% interval) |
|---|---:|---:|---:|---:|---:|---:|---|
| FINAL | 161 | 198 | 170 | .0317 | .3843 | .2576 | Reference |
| FOCUS_YN | 159 | 200 | 161 | .0385 | .3582 | .2433 | −2.17 [−8.18, +5.34] |
| BASE_FOIL | 153 | 171 | 113 | .1251 | .2156 | .1830 | −0.15 [−12.99, +10.30] |
| FOCUS_FOIL | 154 | 187 | 143 | .1095 | .2521 | .2009 | +2.44 [−10.16, +14.21] |
| WRONG_FOIL | 151 | 186 | 129 | .1098 | .2409 | .1938 | −4.62 [−14.72, +9.40] |

Keeping the five-way wording fixed, focus improves the macro ranking by +2.58 pp [−0.53, +7.97] against the original crop and by +7.06 pp [+0.54, +18.80] against the wrong area. The corrected region has some local discriminative information under this question. Its Brier is worse than the original crop (+.01782) and wrong area (+.00707) when the question is held constant. Keeping focus fixed, the five-way format improves overall calibration (macro Brier −.04245 [−.08046, −.00830]), and sorting remains inconclusive (+4.60 pp [−10.48, +16.87]). The pooled Brier improvement against FINAL is dominated by lower errors on negatives. Among the 576 joint-arm records, the five-way top choice is “neither” 211 times and “cannot tell” five times. All five-way arms emit valid option tokens in all records.

The preregistered gate requires +3 pp, a positive lower interval, four positive directions and pooled recall loss no larger than 2 pp. Those checks fail. C2 retains 11/13 matching candidates and C5 falls from 19/20 to 17/20, failing the maximum 5 pp KITTI recall loss for C5. Positive point contrasts against BASE_FOIL and WRONG_FOIL pass. These results do not justify substituting the joint arm in the relation kernel or using it as recursive optimization feedback.

## Feasible scope on the original clock

The GT-free audit covers 148 direction–videos, 3,506 expression episodes and the complete 14,038 paid addresses. There are 2,714 episodes with a supported first contrast. Of the addresses, 7,334 (52.24%) support the tested grammar and required observations. Another 6,470 have no supported foil and 234 motion addresses lack the required earlier observation. This is a query and timing feasibility count.

| Direction | Usable / paid | Usable ratio |
|---|---:|---:|
| C1 | 883 / 883 | 100.00% |
| C2 | 2,044 / 5,228 | 39.10% |
| C3 | 764 / 908 | 84.14% |
| C4 | 843 / 908 | 92.84% |
| C5 | 1,917 / 5,228 | 36.67% |
| C6 | 883 / 883 | 100.00% |

## Cost and sealing

Each arm uses 576 candidate calls, 1,152 images and 115,232 actual visual tokens. The original input uses 35,370 language tokens, focus-only 40,986, original with competition 63,996 and the two focus competition arms 69,612 each. Measured forward totals are 47.28, 54.02, 47.95, 50.19 and 48.55 seconds, respectively. These are summed measurements from shared GPUs. The parallel launch took 95.61 seconds, with maximum allocated memory 4.435 GiB. Physical GPUs 7, 2, 5, 0, 4, 3 and 6 met admission at launch. GPU 1 was below the launch admission margin; the run made no changes to other processes. The test uses 2,880 main samples and 28 native-return parity samples, with the original batch size of four. There are no optimizer updates. Seven workers verify the same frozen teacher hash.

All 576 candidate-arm sets have the same peripheral render and the same visual token count. Render hashes agree between FINAL and BASE_FOIL and between FOCUS_YN and FOCUS_FOIL. The correct-area render differs from both the standard and wrong-area render on every candidate. All earlier RGB offsets are past-only and all trail observations are at or before the query frame. The seven sealed worker artifacts match their manifest SHA256 values. Planning, coverage, and GPU scoring opened zero target GT; matching was independently computed after sealing. No new full TrackEval run or cold-start speed result is attributed to this probe.

Run artifacts are under `/data3/user/FlexHook-TTA-A800/a100_runs/visual_classical_20261121/six_direction_20261122/face_foil_foveation_20261202/`. The plan SHA256 is `3246c8cfcb33bcb3d6c9f39a6faa93e5419b9acd24713cbd9728bd23cba0b5a7` and the pre-GT seal SHA256 is `b1e6f87636b7c895f58fc24d589e611fec456c80b082740a185014b0a870d0b8`.

[Preregistered protocol](face_foil_foveation_20261202_protocol.md) · [Per-arm receipts and diagnostics](face_foil_foveation_20261202.json) · [Full clock coverage audit](face_foil_coverage_20261202.json)
