# Tracking through an ID gap with the same paid observations

The online assignment arm reaches **43.661185 HOTA**, compared with **43.660153** for the adopted reference. The matched gain is **+0.001032** (95% interval [+0.000077, +0.001581]), in four of six directions. The mean improvement is below the preregistered +0.3 gate. Ranking at identical per-frame counts drops by 0.001567 HOTA. The mechanism does not qualify for a full-method build. The adopted result remains 43.660153, +5.079 over the best same-paid baseline and −1.265 against the strongest full-budget baseline.

## Official tracking comparison

All 148 direction–videos, 3,506 expressions and 14,038 original teacher answers are reused on the same full candidate bank. Student and teacher are frozen; input teacher evidence is from the original actual paid clock. There are 740 new sealed predictions and 148 immutable parent references. Official TrackEval aggregation and the independent sufficient-statistic implementation agree within 1.43e−14. Intervals use 2,000 paired draws at seed 0, clustered by video for Dance and original recording for SportsMOT; KITTI direction effects are point estimates. The target-stratified macro draws include paired KITTI resampling, used by the existing evaluator.

| Direction | Parent | Motion only | Fixed fusion | Online fusion | Online rank at parent count | Parent rank at online count | Online Δ (95% interval or point) |
|---|---:|---:|---:|---:|---:|---:|---|
| C1 | 34.678870 | 34.679139 | 34.679139 | 34.679800 | 34.678609 | 34.679800 | +0.000930 [0, +0.002678] |
| C2 | 32.399554 | 32.403418 | 32.404204 | 32.404204 | 32.394648 | 32.399626 | +0.004650 |
| C3 | 65.379444 | 65.380057 | 65.379699 | 65.379699 | 65.379411 | 65.381068 | +0.000255 [−0.001015, +0.001404] |
| C4 | 65.153840 | 65.154249 | 65.154471 | 65.154471 | 65.153692 | 65.153770 | +0.000631 [0, +0.001474] |
| C5 | 31.688999 | 31.689117 | 31.688725 | 31.688725 | 31.684942 | 31.687105 | −0.000275 |
| C6 | 32.660213 | 32.660213 | 32.660212 | 32.660212 | 32.660213 | 32.660212 | −0.0000004 [−0.0000021, 0] |
| Mean | 43.660153 | 43.661032 | 43.661075 | 43.661185 | 43.658586 | 43.660264 | +0.001032 [+0.000077, +0.001581] |

| Direction | Online DetA | Online DetRe | Online AssA | Online IDF1 | Δ official TP50 | Δ official FP50 | Δ output rows | Δ IDSW |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C1 | 35.861831 | 57.898550 | 33.584117 | 32.127207 | +3 | 0 | +3 | 0 |
| C2 | 20.802834 | 35.053909 | 50.600719 | 34.286915 | +26 | −54 | −28 | −1 |
| C3 | 65.343652 | 77.429758 | 65.435794 | 68.321274 | +20 | −1 | +19 | 0 |
| C4 | 64.159341 | 73.784877 | 66.184350 | 67.770563 | +45 | −11 | +34 | +1 |
| C5 | 20.585333 | 34.620224 | 48.925476 | 33.967852 | −17 | −32 | −49 | −1 |
| C6 | 31.597269 | 52.711514 | 33.830597 | 30.691861 | −1 | 0 | −1 | −1 |

## Physical identity and scope

An edge connects a previously seen and presently missing ID to a never-before-seen one. An offer is supported by an actual paid answer to the original query and the old ID. An eligible cell falls within the causal hold and has no direct new-ID veto. It may already agree with the parent. For the rightmost columns, annotations are joined across referring queries in a frame and matched to the fixed MOT boxes once with the existing one-to-one IoU≥.5 rule. A missing endpoint can reflect absent referring annotation or a failed match. These are diagnostics, not training labels.

| Direction | Online edges | Edges with offers | Affected eligibility | Same GT ID | Different GT ID | Missing a GT endpoint | Past return checks | True + / − | False + / − |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| C1 | 36 | 5 | 66 | 10 | 13 | 13 | 714 | 8 / 0 | 0 / 5 |
| C2 | 17 | 11 | 461 | 13 | 1 | 3 | 0 | 38 / 11 | 34 / 89 |
| C3 | 36 | 7 | 404 | 32 | 0 | 4 | 37 | 22 / 2 | 51 / 52 |
| C4 | 36 | 4 | 200 | 32 | 0 | 4 | 37 | 45 / 0 | 1 / 12 |
| C5 | 17 | 15 | 336 | 13 | 1 | 3 | 0 | 8 / 26 | 28 / 59 |
| C6 | 36 | 7 | 40 | 10 | 13 | 13 | 714 | 0 / 1 | 0 / 0 |
| Total | 178 | 49 | 1,507 | 110 | 28 | 40 | 1,502 | 121 / 40 | 114 / 217 |

Of the 49 edges with evidence, 32 join the same matched object, ten link different matched objects and seven have an unmatched endpoint. In C5 alone, even same-object links discard 24 true rows and recover five. Correct motion/appearance association and an accurate transferable referring judgment are separate conditions. C1 and C6 have the same physical videos and return tests. Their evidence-bearing links differ because they reuse the original arms' different teacher answers. C6 has no supported same-object link among its seven evidence-bearing edges.

The intervention edits 492 candidate–query cells. The feedback has no eligible natural return checks in either KITTI direction. It changes selected edge sets only for Dance, with a symmetric difference of three edges per direction relative to fixed fusion. In both Sports directions, the appearance expert scores better than motion on held return-ID prediction (mean log loss .516 vs .886), yet the resulting masks match fixed fusion. Online minus fixed is +0.000110 HOTA [0, +0.000401]. The result supports a local role for visual continuity. Its small coverage and source-answer errors do not support relying on this feedback for a large all-domain gain.

## Evidence and cost

Mask generation took 15.43 seconds on CPU and passed independent prefix comparison for every unit. It opened zero target GT, used zero additional teacher calls, and used zero GPUs. Official evaluation plus aggregation took 49.78 seconds; the identity attribution ran separately after the same pre-GT seal. The HOTA comparison retains the actual original 14,038 paid answers for every arm. The fresh extra inference scale and training budgets of historical controls are unchanged. These numbers are replay costs and do not establish a new cold-start time.

The generating program pins the native margins, existing visual measurements, teacher journals, and adopted parent seals. All 740 new outputs and their pre-GT per-unit receipts remain at `/data3/user/FlexHook-TTA-A800/a100_runs/visual_classical_20261121/six_direction_20261122/face_track_handoff_20261202/`. The manifest SHA256 is `d1476004f099a149a5a24803face592e3adf11b03776854087f009680e27988d`.

[Registered protocol](face_track_handoff_20261202_protocol.md) · [Official metrics, intervals and costs](face_track_handoff_20261202.json) · [Independent object-identity attribution](face_track_handoff_20261202_identity.json)
