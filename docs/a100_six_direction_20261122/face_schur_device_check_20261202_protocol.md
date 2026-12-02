# Same-answer FP64 solver timing

A profile of the sealed C2/0019 MARGIN stream used 172.95 seconds on one CPU thread. The unchanged replay ran in 44.01 seconds when the two existing FP64 Schur streams were placed on A800. Both produced the same 1,417,720 binary candidate decisions. The CUDA prototype is measured separately from the live experiment and from the cold-start teacher benchmark.

Confirm on one sealed MARGIN video per direction. Select the video with the longest recorded question journal, breaking ties by video name. The comparison holds the causal frame stream, real answer journal, input features, ranker, candidate masks, and readout fixed. The FP64 Schur device is the only change. Reverse the order of CPU and GPU runs on alternating directions. Record wall time, actual replay size, GPU allocation, maximum and mean raw score difference, and output equality against both the sealed CPU prediction and an independently truncated CUDA replay. Each receipt must retain zero GT openings and zero new teacher calls.

This test measures the solver and readout under fixed paid inputs on a shared A800 host. It can support device selection for later experiments. Live acquisition still requires its own address and actual-traffic equivalence check, and end-to-end speed remains a separate cold-start comparison. The initial run continues with its original CPU policy.
