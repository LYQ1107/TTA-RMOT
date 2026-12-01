# 一次视觉观察可为多少句指代提供证据

198 帧，1,904 个候选，3,706 个表达列表。每个候选在两个视路中各做一次真实的冻结教师语言前向。预报在该帧整句软答揭示之前锁定。两种策略各逻辑购买一条已有 CROP 软答；同帧未复核的公共子集排除两种策略任一选择的位置。全量整句 CROP 列仅在封存后的评测进程读取。

| 方向 | 视路 | 范围 | 方法 | 候选行 | GT Brier | 教师 Brier | 混合列表 | 同帧 AUROC | 同帧 R@1 |
|---|---|---|---|---|---|---|---|---|---|
| C1 | CROP | ALL | SOURCE | 6426 | 0.068 | 0.126 | 77 | 0.487 | 0.351 |
| C1 | CROP | ALL | ABS | 6426 | 0.310 | 0.258 | 77 | 0.489 | 0.351 |
| C1 | CROP | ALL | REL | 6426 | 0.308 | 0.268 | 77 | 0.489 | 0.351 |
| C1 | CROP | ALL | SHAM | 6426 | 0.309 | 0.282 | 77 | 0.513 | 0.351 |
| C1 | CROP | ALL | HALF | 6426 | 0.116 | 0.125 | 77 | 0.481 | 0.338 |
| C1 | CROP | ALL | ACTIVE | 6426 | 0.100 | 0.108 | 77 | 0.492 | 0.338 |
| C1 | CROP | ALL | RANDOM | 6426 | 0.100 | 0.114 | 77 | 0.492 | 0.338 |
| C1 | CROP | ALL | DENSE_CROP | 6426 | 0.080 | 0.000 | 77 | 0.914 | 0.818 |
| C1 | CROP | UNASKED | SOURCE | 6326 | 0.069 | 0.126 | 77 | 0.485 | 0.338 |
| C1 | CROP | UNASKED | ABS | 6326 | 0.308 | 0.257 | 77 | 0.493 | 0.390 |
| C1 | CROP | UNASKED | REL | 6326 | 0.305 | 0.267 | 77 | 0.493 | 0.390 |
| C1 | CROP | UNASKED | SHAM | 6326 | 0.309 | 0.282 | 77 | 0.510 | 0.351 |
| C1 | CROP | UNASKED | HALF | 6326 | 0.116 | 0.125 | 77 | 0.486 | 0.377 |
| C1 | CROP | UNASKED | ACTIVE | 6326 | 0.100 | 0.108 | 77 | 0.496 | 0.377 |
| C1 | CROP | UNASKED | RANDOM | 6326 | 0.100 | 0.114 | 77 | 0.496 | 0.377 |
| C1 | CROP | UNASKED | DENSE_CROP | 6326 | 0.080 | 0.000 | 77 | 0.915 | 0.818 |
| C1 | DUAL | ALL | SOURCE | 6426 | 0.068 | 0.126 | 77 | 0.487 | 0.351 |
| C1 | DUAL | ALL | ABS | 6426 | 0.268 | 0.242 | 77 | 0.503 | 0.364 |
| C1 | DUAL | ALL | REL | 6426 | 0.317 | 0.278 | 77 | 0.503 | 0.364 |
| C1 | DUAL | ALL | SHAM | 6426 | 0.318 | 0.293 | 77 | 0.526 | 0.351 |
| C1 | DUAL | ALL | HALF | 6426 | 0.118 | 0.127 | 77 | 0.494 | 0.364 |
| C1 | DUAL | ALL | ACTIVE | 6426 | 0.117 | 0.119 | 77 | 0.505 | 0.377 |
| C1 | DUAL | ALL | RANDOM | 6426 | 0.101 | 0.116 | 77 | 0.501 | 0.364 |
| C1 | DUAL | ALL | DENSE_CROP | 6426 | 0.080 | 0.000 | 77 | 0.914 | 0.818 |
| C1 | DUAL | UNASKED | SOURCE | 6326 | 0.069 | 0.126 | 77 | 0.485 | 0.351 |
| C1 | DUAL | UNASKED | ABS | 6326 | 0.266 | 0.240 | 77 | 0.503 | 0.364 |
| C1 | DUAL | UNASKED | REL | 6326 | 0.314 | 0.276 | 77 | 0.503 | 0.364 |
| C1 | DUAL | UNASKED | SHAM | 6326 | 0.319 | 0.293 | 77 | 0.527 | 0.351 |
| C1 | DUAL | UNASKED | HALF | 6326 | 0.118 | 0.127 | 77 | 0.494 | 0.364 |
| C1 | DUAL | UNASKED | ACTIVE | 6326 | 0.117 | 0.119 | 77 | 0.505 | 0.377 |
| C1 | DUAL | UNASKED | RANDOM | 6326 | 0.101 | 0.116 | 77 | 0.500 | 0.364 |
| C1 | DUAL | UNASKED | DENSE_CROP | 6326 | 0.080 | 0.000 | 77 | 0.916 | 0.831 |
| C2 | CROP | ALL | SOURCE | 8940 | 0.153 | 0.186 | 758 | 0.524 | 0.330 |
| C2 | CROP | ALL | ABS | 8940 | 0.379 | 0.215 | 758 | 0.567 | 0.387 |
| C2 | CROP | ALL | REL | 8940 | 0.264 | 0.143 | 758 | 0.567 | 0.387 |
| C2 | CROP | ALL | SHAM | 8940 | 0.276 | 0.165 | 758 | 0.477 | 0.327 |
| C2 | CROP | ALL | HALF | 8940 | 0.146 | 0.102 | 758 | 0.564 | 0.383 |
| C2 | CROP | ALL | ACTIVE | 8940 | 0.145 | 0.100 | 758 | 0.564 | 0.383 |
| C2 | CROP | ALL | RANDOM | 8940 | 0.145 | 0.100 | 758 | 0.564 | 0.384 |
| C2 | CROP | ALL | DENSE_CROP | 8940 | 0.161 | 0.000 | 758 | 0.729 | 0.577 |
| C2 | CROP | UNASKED | SOURCE | 8884 | 0.153 | 0.186 | 749 | 0.525 | 0.331 |
| C2 | CROP | UNASKED | ABS | 8884 | 0.378 | 0.215 | 749 | 0.562 | 0.382 |
| C2 | CROP | UNASKED | REL | 8884 | 0.264 | 0.143 | 749 | 0.562 | 0.382 |
| C2 | CROP | UNASKED | SHAM | 8884 | 0.276 | 0.165 | 749 | 0.481 | 0.330 |
| C2 | CROP | UNASKED | HALF | 8884 | 0.145 | 0.101 | 749 | 0.558 | 0.377 |
| C2 | CROP | UNASKED | ACTIVE | 8884 | 0.145 | 0.100 | 749 | 0.558 | 0.377 |
| C2 | CROP | UNASKED | RANDOM | 8884 | 0.145 | 0.100 | 749 | 0.558 | 0.378 |
| C2 | CROP | UNASKED | DENSE_CROP | 8884 | 0.162 | 0.000 | 749 | 0.725 | 0.574 |
| C2 | DUAL | ALL | SOURCE | 8940 | 0.153 | 0.186 | 758 | 0.524 | 0.330 |
| C2 | DUAL | ALL | ABS | 8940 | 0.248 | 0.169 | 758 | 0.590 | 0.483 |
| C2 | DUAL | ALL | REL | 8940 | 0.308 | 0.184 | 758 | 0.590 | 0.483 |
| C2 | DUAL | ALL | SHAM | 8940 | 0.322 | 0.208 | 758 | 0.486 | 0.317 |
| C2 | DUAL | ALL | HALF | 8940 | 0.155 | 0.110 | 758 | 0.579 | 0.446 |
| C2 | DUAL | ALL | ACTIVE | 8940 | 0.157 | 0.109 | 758 | 0.580 | 0.450 |
| C2 | DUAL | ALL | RANDOM | 8940 | 0.154 | 0.109 | 758 | 0.579 | 0.445 |
| C2 | DUAL | ALL | DENSE_CROP | 8940 | 0.161 | 0.000 | 758 | 0.729 | 0.577 |
| C2 | DUAL | UNASKED | SOURCE | 8884 | 0.152 | 0.185 | 747 | 0.524 | 0.331 |
| C2 | DUAL | UNASKED | ABS | 8884 | 0.247 | 0.168 | 747 | 0.587 | 0.481 |
| C2 | DUAL | UNASKED | REL | 8884 | 0.307 | 0.184 | 747 | 0.587 | 0.481 |
| C2 | DUAL | UNASKED | SHAM | 8884 | 0.322 | 0.208 | 747 | 0.486 | 0.319 |
| C2 | DUAL | UNASKED | HALF | 8884 | 0.155 | 0.110 | 747 | 0.576 | 0.443 |
| C2 | DUAL | UNASKED | ACTIVE | 8884 | 0.156 | 0.109 | 747 | 0.577 | 0.447 |
| C2 | DUAL | UNASKED | RANDOM | 8884 | 0.154 | 0.109 | 747 | 0.577 | 0.442 |
| C2 | DUAL | UNASKED | DENSE_CROP | 8884 | 0.162 | 0.000 | 747 | 0.725 | 0.573 |
| C3 | CROP | ALL | SOURCE | 13540 | 0.280 | 0.308 | 894 | 0.695 | 0.660 |
| C3 | CROP | ALL | ABS | 13540 | 0.291 | 0.152 | 894 | 0.622 | 0.593 |
| C3 | CROP | ALL | REL | 13540 | 0.253 | 0.180 | 894 | 0.622 | 0.593 |
| C3 | CROP | ALL | SHAM | 13540 | 0.282 | 0.219 | 894 | 0.495 | 0.414 |
| C3 | CROP | ALL | HALF | 13540 | 0.207 | 0.184 | 894 | 0.698 | 0.700 |
| C3 | CROP | ALL | ACTIVE | 13540 | 0.202 | 0.173 | 894 | 0.695 | 0.688 |
| C3 | CROP | ALL | RANDOM | 13540 | 0.204 | 0.173 | 894 | 0.695 | 0.687 |
| C3 | CROP | ALL | DENSE_CROP | 13540 | 0.140 | 0.000 | 894 | 0.825 | 0.786 |
| C3 | CROP | UNASKED | SOURCE | 13300 | 0.279 | 0.306 | 888 | 0.696 | 0.659 |
| C3 | CROP | UNASKED | ABS | 13300 | 0.291 | 0.153 | 888 | 0.625 | 0.599 |
| C3 | CROP | UNASKED | REL | 13300 | 0.251 | 0.179 | 888 | 0.625 | 0.599 |
| C3 | CROP | UNASKED | SHAM | 13300 | 0.282 | 0.219 | 888 | 0.494 | 0.413 |
| C3 | CROP | UNASKED | HALF | 13300 | 0.206 | 0.184 | 888 | 0.698 | 0.700 |
| C3 | CROP | UNASKED | ACTIVE | 13300 | 0.201 | 0.173 | 888 | 0.695 | 0.688 |
| C3 | CROP | UNASKED | RANDOM | 13300 | 0.203 | 0.172 | 888 | 0.696 | 0.689 |
| C3 | CROP | UNASKED | DENSE_CROP | 13300 | 0.139 | 0.000 | 888 | 0.826 | 0.789 |
| C3 | DUAL | ALL | SOURCE | 13540 | 0.280 | 0.308 | 894 | 0.695 | 0.660 |
| C3 | DUAL | ALL | ABS | 13540 | 0.280 | 0.167 | 894 | 0.554 | 0.568 |
| C3 | DUAL | ALL | REL | 13540 | 0.277 | 0.204 | 894 | 0.554 | 0.568 |
| C3 | DUAL | ALL | SHAM | 13540 | 0.297 | 0.234 | 894 | 0.512 | 0.426 |
| C3 | DUAL | ALL | HALF | 13540 | 0.215 | 0.192 | 894 | 0.651 | 0.650 |
| C3 | DUAL | ALL | ACTIVE | 13540 | 0.208 | 0.179 | 894 | 0.647 | 0.648 |
| C3 | DUAL | ALL | RANDOM | 13540 | 0.214 | 0.183 | 894 | 0.646 | 0.641 |
| C3 | DUAL | ALL | DENSE_CROP | 13540 | 0.140 | 0.000 | 894 | 0.825 | 0.786 |
| C3 | DUAL | UNASKED | SOURCE | 13301 | 0.278 | 0.306 | 890 | 0.697 | 0.661 |
| C3 | DUAL | UNASKED | ABS | 13301 | 0.281 | 0.167 | 890 | 0.555 | 0.575 |
| C3 | DUAL | UNASKED | REL | 13301 | 0.276 | 0.202 | 890 | 0.555 | 0.575 |
| C3 | DUAL | UNASKED | SHAM | 13301 | 0.298 | 0.234 | 890 | 0.512 | 0.427 |
| C3 | DUAL | UNASKED | HALF | 13301 | 0.215 | 0.192 | 890 | 0.651 | 0.647 |
| C3 | DUAL | UNASKED | ACTIVE | 13301 | 0.208 | 0.179 | 890 | 0.646 | 0.644 |
| C3 | DUAL | UNASKED | RANDOM | 13301 | 0.214 | 0.183 | 890 | 0.645 | 0.638 |
| C3 | DUAL | UNASKED | DENSE_CROP | 13301 | 0.140 | 0.000 | 890 | 0.826 | 0.791 |
| C4 | CROP | ALL | SOURCE | 13540 | 0.477 | 0.532 | 894 | 0.597 | 0.549 |
| C4 | CROP | ALL | ABS | 13540 | 0.291 | 0.152 | 894 | 0.622 | 0.593 |
| C4 | CROP | ALL | REL | 13540 | 0.253 | 0.180 | 894 | 0.622 | 0.593 |
| C4 | CROP | ALL | SHAM | 13540 | 0.282 | 0.219 | 894 | 0.495 | 0.414 |
| C4 | CROP | ALL | HALF | 13540 | 0.299 | 0.290 | 894 | 0.633 | 0.595 |
| C4 | CROP | ALL | ACTIVE | 13540 | 0.262 | 0.243 | 894 | 0.636 | 0.597 |
| C4 | CROP | ALL | RANDOM | 13540 | 0.278 | 0.257 | 894 | 0.631 | 0.596 |
| C4 | CROP | ALL | DENSE_CROP | 13540 | 0.140 | 0.000 | 894 | 0.825 | 0.786 |
| C4 | CROP | UNASKED | SOURCE | 13301 | 0.475 | 0.529 | 892 | 0.597 | 0.546 |
| C4 | CROP | UNASKED | ABS | 13301 | 0.292 | 0.153 | 892 | 0.621 | 0.594 |
| C4 | CROP | UNASKED | REL | 13301 | 0.253 | 0.181 | 892 | 0.621 | 0.594 |
| C4 | CROP | UNASKED | SHAM | 13301 | 0.282 | 0.219 | 892 | 0.494 | 0.413 |
| C4 | CROP | UNASKED | HALF | 13301 | 0.299 | 0.290 | 892 | 0.632 | 0.596 |
| C4 | CROP | UNASKED | ACTIVE | 13301 | 0.262 | 0.243 | 892 | 0.634 | 0.600 |
| C4 | CROP | UNASKED | RANDOM | 13301 | 0.278 | 0.257 | 892 | 0.630 | 0.598 |
| C4 | CROP | UNASKED | DENSE_CROP | 13301 | 0.140 | 0.000 | 892 | 0.824 | 0.785 |
| C4 | DUAL | ALL | SOURCE | 13540 | 0.477 | 0.532 | 894 | 0.597 | 0.549 |
| C4 | DUAL | ALL | ABS | 13540 | 0.280 | 0.167 | 894 | 0.554 | 0.568 |
| C4 | DUAL | ALL | REL | 13540 | 0.277 | 0.204 | 894 | 0.554 | 0.568 |
| C4 | DUAL | ALL | SHAM | 13540 | 0.297 | 0.234 | 894 | 0.512 | 0.426 |
| C4 | DUAL | ALL | HALF | 13540 | 0.306 | 0.297 | 894 | 0.573 | 0.574 |
| C4 | DUAL | ALL | ACTIVE | 13540 | 0.284 | 0.263 | 894 | 0.571 | 0.581 |
| C4 | DUAL | ALL | RANDOM | 13540 | 0.289 | 0.268 | 894 | 0.570 | 0.572 |
| C4 | DUAL | ALL | DENSE_CROP | 13540 | 0.140 | 0.000 | 894 | 0.825 | 0.786 |
| C4 | DUAL | UNASKED | SOURCE | 13301 | 0.475 | 0.530 | 890 | 0.596 | 0.548 |
| C4 | DUAL | UNASKED | ABS | 13301 | 0.280 | 0.167 | 890 | 0.554 | 0.567 |
| C4 | DUAL | UNASKED | REL | 13301 | 0.277 | 0.204 | 890 | 0.554 | 0.567 |
| C4 | DUAL | UNASKED | SHAM | 13301 | 0.297 | 0.233 | 890 | 0.512 | 0.426 |
| C4 | DUAL | UNASKED | HALF | 13301 | 0.306 | 0.297 | 890 | 0.572 | 0.572 |
| C4 | DUAL | UNASKED | ACTIVE | 13301 | 0.284 | 0.263 | 890 | 0.570 | 0.576 |
| C4 | DUAL | UNASKED | RANDOM | 13301 | 0.289 | 0.269 | 890 | 0.569 | 0.570 |
| C4 | DUAL | UNASKED | DENSE_CROP | 13301 | 0.140 | 0.000 | 890 | 0.825 | 0.787 |
| C5 | CROP | ALL | SOURCE | 8940 | 0.173 | 0.188 | 758 | 0.652 | 0.496 |
| C5 | CROP | ALL | ABS | 8940 | 0.379 | 0.215 | 758 | 0.567 | 0.387 |
| C5 | CROP | ALL | REL | 8940 | 0.264 | 0.143 | 758 | 0.567 | 0.387 |
| C5 | CROP | ALL | SHAM | 8940 | 0.276 | 0.165 | 758 | 0.477 | 0.327 |
| C5 | CROP | ALL | HALF | 8940 | 0.161 | 0.108 | 758 | 0.644 | 0.497 |
| C5 | CROP | ALL | ACTIVE | 8940 | 0.161 | 0.108 | 758 | 0.645 | 0.501 |
| C5 | CROP | ALL | RANDOM | 8940 | 0.161 | 0.107 | 758 | 0.645 | 0.500 |
| C5 | CROP | ALL | DENSE_CROP | 8940 | 0.161 | 0.000 | 758 | 0.729 | 0.577 |
| C5 | CROP | UNASKED | SOURCE | 8884 | 0.172 | 0.187 | 746 | 0.653 | 0.499 |
| C5 | CROP | UNASKED | ABS | 8884 | 0.379 | 0.215 | 746 | 0.559 | 0.378 |
| C5 | CROP | UNASKED | REL | 8884 | 0.264 | 0.143 | 746 | 0.559 | 0.378 |
| C5 | CROP | UNASKED | SHAM | 8884 | 0.276 | 0.165 | 746 | 0.482 | 0.332 |
| C5 | CROP | UNASKED | HALF | 8884 | 0.161 | 0.108 | 746 | 0.640 | 0.493 |
| C5 | CROP | UNASKED | ACTIVE | 8884 | 0.161 | 0.108 | 746 | 0.641 | 0.497 |
| C5 | CROP | UNASKED | RANDOM | 8884 | 0.161 | 0.107 | 746 | 0.641 | 0.495 |
| C5 | CROP | UNASKED | DENSE_CROP | 8884 | 0.162 | 0.000 | 746 | 0.726 | 0.572 |
| C5 | DUAL | ALL | SOURCE | 8940 | 0.173 | 0.188 | 758 | 0.652 | 0.496 |
| C5 | DUAL | ALL | ABS | 8940 | 0.248 | 0.169 | 758 | 0.590 | 0.483 |
| C5 | DUAL | ALL | REL | 8940 | 0.308 | 0.184 | 758 | 0.590 | 0.483 |
| C5 | DUAL | ALL | SHAM | 8940 | 0.322 | 0.208 | 758 | 0.486 | 0.317 |
| C5 | DUAL | ALL | HALF | 8940 | 0.172 | 0.118 | 758 | 0.638 | 0.516 |
| C5 | DUAL | ALL | ACTIVE | 8940 | 0.173 | 0.119 | 758 | 0.638 | 0.513 |
| C5 | DUAL | ALL | RANDOM | 8940 | 0.172 | 0.118 | 758 | 0.638 | 0.518 |
| C5 | DUAL | ALL | DENSE_CROP | 8940 | 0.161 | 0.000 | 758 | 0.729 | 0.577 |
| C5 | DUAL | UNASKED | SOURCE | 8885 | 0.172 | 0.187 | 748 | 0.652 | 0.497 |
| C5 | DUAL | UNASKED | ABS | 8885 | 0.247 | 0.168 | 748 | 0.588 | 0.481 |
| C5 | DUAL | UNASKED | REL | 8885 | 0.307 | 0.183 | 748 | 0.588 | 0.481 |
| C5 | DUAL | UNASKED | SHAM | 8885 | 0.322 | 0.208 | 748 | 0.486 | 0.320 |
| C5 | DUAL | UNASKED | HALF | 8885 | 0.172 | 0.118 | 748 | 0.638 | 0.515 |
| C5 | DUAL | UNASKED | ACTIVE | 8885 | 0.173 | 0.119 | 748 | 0.638 | 0.512 |
| C5 | DUAL | UNASKED | RANDOM | 8885 | 0.172 | 0.117 | 748 | 0.637 | 0.517 |
| C5 | DUAL | UNASKED | DENSE_CROP | 8885 | 0.161 | 0.000 | 748 | 0.726 | 0.576 |
| C6 | CROP | ALL | SOURCE | 6426 | 0.161 | 0.172 | 77 | 0.716 | 0.571 |
| C6 | CROP | ALL | ABS | 6426 | 0.310 | 0.258 | 77 | 0.489 | 0.351 |
| C6 | CROP | ALL | REL | 6426 | 0.308 | 0.268 | 77 | 0.489 | 0.351 |
| C6 | CROP | ALL | SHAM | 6426 | 0.309 | 0.282 | 77 | 0.513 | 0.351 |
| C6 | CROP | ALL | HALF | 6426 | 0.171 | 0.157 | 77 | 0.562 | 0.429 |
| C6 | CROP | ALL | ACTIVE | 6426 | 0.158 | 0.143 | 77 | 0.620 | 0.455 |
| C6 | CROP | ALL | RANDOM | 6426 | 0.164 | 0.148 | 77 | 0.561 | 0.429 |
| C6 | CROP | ALL | DENSE_CROP | 6426 | 0.080 | 0.000 | 77 | 0.914 | 0.818 |
| C6 | CROP | UNASKED | SOURCE | 6327 | 0.162 | 0.172 | 75 | 0.714 | 0.573 |
| C6 | CROP | UNASKED | ABS | 6327 | 0.309 | 0.257 | 75 | 0.492 | 0.373 |
| C6 | CROP | UNASKED | REL | 6327 | 0.306 | 0.267 | 75 | 0.492 | 0.373 |
| C6 | CROP | UNASKED | SHAM | 6327 | 0.309 | 0.282 | 75 | 0.515 | 0.360 |
| C6 | CROP | UNASKED | HALF | 6327 | 0.171 | 0.156 | 75 | 0.566 | 0.427 |
| C6 | CROP | UNASKED | ACTIVE | 6327 | 0.157 | 0.143 | 75 | 0.613 | 0.453 |
| C6 | CROP | UNASKED | RANDOM | 6327 | 0.164 | 0.148 | 75 | 0.564 | 0.427 |
| C6 | CROP | UNASKED | DENSE_CROP | 6327 | 0.080 | 0.000 | 75 | 0.915 | 0.827 |
| C6 | DUAL | ALL | SOURCE | 6426 | 0.161 | 0.172 | 77 | 0.716 | 0.571 |
| C6 | DUAL | ALL | ABS | 6426 | 0.268 | 0.242 | 77 | 0.503 | 0.364 |
| C6 | DUAL | ALL | REL | 6426 | 0.317 | 0.278 | 77 | 0.503 | 0.364 |
| C6 | DUAL | ALL | SHAM | 6426 | 0.318 | 0.293 | 77 | 0.526 | 0.351 |
| C6 | DUAL | ALL | HALF | 6426 | 0.173 | 0.159 | 77 | 0.570 | 0.390 |
| C6 | DUAL | ALL | ACTIVE | 6426 | 0.163 | 0.149 | 77 | 0.579 | 0.390 |
| C6 | DUAL | ALL | RANDOM | 6426 | 0.165 | 0.150 | 77 | 0.577 | 0.377 |
| C6 | DUAL | ALL | DENSE_CROP | 6426 | 0.080 | 0.000 | 77 | 0.914 | 0.818 |
| C6 | DUAL | UNASKED | SOURCE | 6326 | 0.162 | 0.172 | 76 | 0.713 | 0.566 |
| C6 | DUAL | UNASKED | ABS | 6326 | 0.267 | 0.241 | 76 | 0.512 | 0.368 |
| C6 | DUAL | UNASKED | REL | 6326 | 0.315 | 0.276 | 76 | 0.512 | 0.368 |
| C6 | DUAL | UNASKED | SHAM | 6326 | 0.319 | 0.293 | 76 | 0.530 | 0.355 |
| C6 | DUAL | UNASKED | HALF | 6326 | 0.173 | 0.158 | 76 | 0.578 | 0.395 |
| C6 | DUAL | UNASKED | ACTIVE | 6326 | 0.163 | 0.149 | 76 | 0.586 | 0.395 |
| C6 | DUAL | UNASKED | RANDOM | 6326 | 0.166 | 0.150 | 76 | 0.585 | 0.382 |
| C6 | DUAL | UNASKED | DENSE_CROP | 6326 | 0.080 | 0.000 | 76 | 0.915 | 0.829 |

| 方向 | 视路 | 范围 | 策略 | 对照 | 指标 | 改善 | 2.5% | 97.5% |
|---|---|---|---|---|---|---|---|---|
| C1 | CROP | ALL | REL | SHAM | Brier | 0.001 | 0.000 | 0.002 |
| C1 | CROP | ALL | REL | SHAM | AUROC | -0.024 | -0.064 | 0.062 |
| C1 | CROP | ALL | REL | SHAM | R@1 | 0.000 | -0.118 | 0.050 |
| C1 | CROP | ALL | REL | SOURCE | Brier | -0.239 | -0.324 | -0.185 |
| C1 | CROP | ALL | REL | SOURCE | AUROC | 0.002 | -0.011 | 0.028 |
| C1 | CROP | ALL | REL | SOURCE | R@1 | 0.000 | -0.059 | 0.025 |
| C1 | CROP | ALL | ABS | SOURCE | Brier | -0.242 | -0.331 | -0.145 |
| C1 | CROP | ALL | ABS | SOURCE | AUROC | 0.002 | -0.011 | 0.028 |
| C1 | CROP | ALL | ABS | SOURCE | R@1 | 0.000 | -0.059 | 0.025 |
| C1 | CROP | ALL | ACTIVE | SOURCE | Brier | -0.031 | -0.042 | -0.019 |
| C1 | CROP | ALL | ACTIVE | SOURCE | AUROC | 0.005 | -0.011 | 0.031 |
| C1 | CROP | ALL | ACTIVE | SOURCE | R@1 | -0.013 | -0.059 | 0.025 |
| C1 | CROP | ALL | ACTIVE | HALF | Brier | 0.016 | 0.003 | 0.032 |
| C1 | CROP | ALL | ACTIVE | HALF | AUROC | 0.011 | -0.010 | 0.050 |
| C1 | CROP | ALL | ACTIVE | HALF | R@1 | 0.000 | 0.000 | 0.000 |
| C1 | CROP | ALL | ACTIVE | RANDOM | Brier | 0.000 | -0.010 | 0.019 |
| C1 | CROP | ALL | ACTIVE | RANDOM | AUROC | -0.000 | -0.001 | 0.000 |
| C1 | CROP | ALL | ACTIVE | RANDOM | R@1 | 0.000 | 0.000 | 0.000 |
| C1 | CROP | ALL | HALF | SOURCE | Brier | -0.047 | -0.067 | -0.031 |
| C1 | CROP | ALL | HALF | SOURCE | AUROC | -0.006 | -0.019 | 0.022 |
| C1 | CROP | ALL | HALF | SOURCE | R@1 | -0.013 | -0.059 | 0.025 |
| C1 | CROP | UNASKED | REL | SHAM | Brier | 0.004 | 0.003 | 0.007 |
| C1 | CROP | UNASKED | REL | SHAM | AUROC | -0.017 | -0.057 | 0.062 |
| C1 | CROP | UNASKED | REL | SHAM | R@1 | 0.039 | 0.000 | 0.050 |
| C1 | CROP | UNASKED | REL | SOURCE | Brier | -0.236 | -0.318 | -0.180 |
| C1 | CROP | UNASKED | REL | SOURCE | AUROC | 0.008 | -0.012 | 0.056 |
| C1 | CROP | UNASKED | REL | SOURCE | R@1 | 0.052 | 0.000 | 0.118 |
| C1 | CROP | UNASKED | ABS | SOURCE | Brier | -0.239 | -0.330 | -0.141 |
| C1 | CROP | UNASKED | ABS | SOURCE | AUROC | 0.008 | -0.012 | 0.056 |
| C1 | CROP | UNASKED | ABS | SOURCE | R@1 | 0.052 | 0.000 | 0.118 |
| C1 | CROP | UNASKED | ACTIVE | SOURCE | Brier | -0.031 | -0.041 | -0.018 |
| C1 | CROP | UNASKED | ACTIVE | SOURCE | AUROC | 0.011 | -0.012 | 0.041 |
| C1 | CROP | UNASKED | ACTIVE | SOURCE | R@1 | 0.039 | -0.050 | 0.118 |
| C1 | CROP | UNASKED | ACTIVE | HALF | Brier | 0.016 | 0.003 | 0.032 |
| C1 | CROP | UNASKED | ACTIVE | HALF | AUROC | 0.011 | -0.010 | 0.050 |
| C1 | CROP | UNASKED | ACTIVE | HALF | R@1 | 0.000 | 0.000 | 0.000 |
| C1 | CROP | UNASKED | ACTIVE | RANDOM | Brier | 0.000 | -0.010 | 0.019 |
| C1 | CROP | UNASKED | ACTIVE | RANDOM | AUROC | -0.000 | -0.001 | 0.000 |
| C1 | CROP | UNASKED | ACTIVE | RANDOM | R@1 | 0.000 | 0.000 | 0.000 |
| C1 | CROP | UNASKED | HALF | SOURCE | Brier | -0.046 | -0.066 | -0.030 |
| C1 | CROP | UNASKED | HALF | SOURCE | AUROC | 0.000 | -0.019 | 0.051 |
| C1 | CROP | UNASKED | HALF | SOURCE | R@1 | 0.039 | -0.050 | 0.118 |
| C1 | DUAL | ALL | REL | SHAM | Brier | 0.001 | 0.000 | 0.002 |
| C1 | DUAL | ALL | REL | SHAM | AUROC | -0.023 | -0.099 | 0.099 |
| C1 | DUAL | ALL | REL | SHAM | R@1 | 0.013 | 0.000 | 0.025 |
| C1 | DUAL | ALL | REL | SOURCE | Brier | -0.249 | -0.325 | -0.193 |
| C1 | DUAL | ALL | REL | SOURCE | AUROC | 0.016 | -0.032 | 0.069 |
| C1 | DUAL | ALL | REL | SOURCE | R@1 | 0.013 | 0.000 | 0.025 |
| C1 | DUAL | ALL | ABS | SOURCE | Brier | -0.200 | -0.285 | -0.121 |
| C1 | DUAL | ALL | ABS | SOURCE | AUROC | 0.016 | -0.032 | 0.069 |
| C1 | DUAL | ALL | ABS | SOURCE | R@1 | 0.013 | 0.000 | 0.025 |
| C1 | DUAL | ALL | ACTIVE | SOURCE | Brier | -0.049 | -0.074 | -0.020 |
| C1 | DUAL | ALL | ACTIVE | SOURCE | AUROC | 0.019 | -0.032 | 0.080 |
| C1 | DUAL | ALL | ACTIVE | SOURCE | R@1 | 0.026 | 0.000 | 0.059 |
| C1 | DUAL | ALL | ACTIVE | HALF | Brier | 0.001 | -0.010 | 0.016 |
| C1 | DUAL | ALL | ACTIVE | HALF | AUROC | 0.011 | 0.000 | 0.037 |
| C1 | DUAL | ALL | ACTIVE | HALF | R@1 | 0.013 | 0.000 | 0.059 |
| C1 | DUAL | ALL | ACTIVE | RANDOM | Brier | -0.016 | -0.030 | 0.001 |
| C1 | DUAL | ALL | ACTIVE | RANDOM | AUROC | 0.005 | 0.000 | 0.013 |
| C1 | DUAL | ALL | ACTIVE | RANDOM | R@1 | 0.013 | 0.000 | 0.059 |
| C1 | DUAL | ALL | HALF | SOURCE | Brier | -0.050 | -0.068 | -0.034 |
| C1 | DUAL | ALL | HALF | SOURCE | AUROC | 0.008 | -0.032 | 0.059 |
| C1 | DUAL | ALL | HALF | SOURCE | R@1 | 0.013 | 0.000 | 0.025 |
| C1 | DUAL | UNASKED | REL | SHAM | Brier | 0.004 | 0.002 | 0.006 |
| C1 | DUAL | UNASKED | REL | SHAM | AUROC | -0.024 | -0.101 | 0.099 |
| C1 | DUAL | UNASKED | REL | SHAM | R@1 | 0.013 | 0.000 | 0.025 |
| C1 | DUAL | UNASKED | REL | SOURCE | Brier | -0.245 | -0.320 | -0.190 |
| C1 | DUAL | UNASKED | REL | SOURCE | AUROC | 0.018 | -0.033 | 0.078 |
| C1 | DUAL | UNASKED | REL | SOURCE | R@1 | 0.013 | 0.000 | 0.025 |
| C1 | DUAL | UNASKED | ABS | SOURCE | Brier | -0.197 | -0.282 | -0.118 |
| C1 | DUAL | UNASKED | ABS | SOURCE | AUROC | 0.018 | -0.033 | 0.078 |
| C1 | DUAL | UNASKED | ABS | SOURCE | R@1 | 0.013 | 0.000 | 0.025 |
| C1 | DUAL | UNASKED | ACTIVE | SOURCE | Brier | -0.048 | -0.073 | -0.019 |
| C1 | DUAL | UNASKED | ACTIVE | SOURCE | AUROC | 0.020 | -0.033 | 0.080 |
| C1 | DUAL | UNASKED | ACTIVE | SOURCE | R@1 | 0.026 | 0.000 | 0.059 |
| C1 | DUAL | UNASKED | ACTIVE | HALF | Brier | 0.001 | -0.011 | 0.016 |
| C1 | DUAL | UNASKED | ACTIVE | HALF | AUROC | 0.011 | 0.000 | 0.037 |
| C1 | DUAL | UNASKED | ACTIVE | HALF | R@1 | 0.013 | 0.000 | 0.059 |
| C1 | DUAL | UNASKED | ACTIVE | RANDOM | Brier | -0.016 | -0.029 | 0.001 |
| C1 | DUAL | UNASKED | ACTIVE | RANDOM | AUROC | 0.005 | 0.000 | 0.013 |
| C1 | DUAL | UNASKED | ACTIVE | RANDOM | R@1 | 0.013 | 0.000 | 0.059 |
| C1 | DUAL | UNASKED | HALF | SOURCE | Brier | -0.049 | -0.067 | -0.033 |
| C1 | DUAL | UNASKED | HALF | SOURCE | AUROC | 0.009 | -0.033 | 0.067 |
| C1 | DUAL | UNASKED | HALF | SOURCE | R@1 | 0.013 | 0.000 | 0.025 |
| C2 | CROP | ALL | REL | SHAM | Brier | 0.012 | — | — |
| C2 | CROP | ALL | REL | SHAM | AUROC | 0.089 | — | — |
| C2 | CROP | ALL | REL | SHAM | R@1 | 0.059 | — | — |
| C2 | CROP | ALL | REL | SOURCE | Brier | -0.111 | — | — |
| C2 | CROP | ALL | REL | SOURCE | AUROC | 0.043 | — | — |
| C2 | CROP | ALL | REL | SOURCE | R@1 | 0.057 | — | — |
| C2 | CROP | ALL | ABS | SOURCE | Brier | -0.225 | — | — |
| C2 | CROP | ALL | ABS | SOURCE | AUROC | 0.043 | — | — |
| C2 | CROP | ALL | ABS | SOURCE | R@1 | 0.057 | — | — |
| C2 | CROP | ALL | ACTIVE | SOURCE | Brier | 0.009 | — | — |
| C2 | CROP | ALL | ACTIVE | SOURCE | AUROC | 0.040 | — | — |
| C2 | CROP | ALL | ACTIVE | SOURCE | R@1 | 0.053 | — | — |
| C2 | CROP | ALL | ACTIVE | HALF | Brier | 0.001 | — | — |
| C2 | CROP | ALL | ACTIVE | HALF | AUROC | -0.000 | — | — |
| C2 | CROP | ALL | ACTIVE | HALF | R@1 | 0.000 | — | — |
| C2 | CROP | ALL | ACTIVE | RANDOM | Brier | 0.000 | — | — |
| C2 | CROP | ALL | ACTIVE | RANDOM | AUROC | 0.000 | — | — |
| C2 | CROP | ALL | ACTIVE | RANDOM | R@1 | -0.001 | — | — |
| C2 | CROP | ALL | HALF | SOURCE | Brier | 0.008 | — | — |
| C2 | CROP | ALL | HALF | SOURCE | AUROC | 0.040 | — | — |
| C2 | CROP | ALL | HALF | SOURCE | R@1 | 0.053 | — | — |
| C2 | CROP | UNASKED | REL | SHAM | Brier | 0.012 | — | — |
| C2 | CROP | UNASKED | REL | SHAM | AUROC | 0.081 | — | — |
| C2 | CROP | UNASKED | REL | SHAM | R@1 | 0.052 | — | — |
| C2 | CROP | UNASKED | REL | SOURCE | Brier | -0.111 | — | — |
| C2 | CROP | UNASKED | REL | SOURCE | AUROC | 0.037 | — | — |
| C2 | CROP | UNASKED | REL | SOURCE | R@1 | 0.051 | — | — |
| C2 | CROP | UNASKED | ABS | SOURCE | Brier | -0.226 | — | — |
| C2 | CROP | UNASKED | ABS | SOURCE | AUROC | 0.037 | — | — |
| C2 | CROP | UNASKED | ABS | SOURCE | R@1 | 0.051 | — | — |
| C2 | CROP | UNASKED | ACTIVE | SOURCE | Brier | 0.008 | — | — |
| C2 | CROP | UNASKED | ACTIVE | SOURCE | AUROC | 0.033 | — | — |
| C2 | CROP | UNASKED | ACTIVE | SOURCE | R@1 | 0.045 | — | — |
| C2 | CROP | UNASKED | ACTIVE | HALF | Brier | 0.001 | — | — |
| C2 | CROP | UNASKED | ACTIVE | HALF | AUROC | -0.000 | — | — |
| C2 | CROP | UNASKED | ACTIVE | HALF | R@1 | 0.000 | — | — |
| C2 | CROP | UNASKED | ACTIVE | RANDOM | Brier | 0.000 | — | — |
| C2 | CROP | UNASKED | ACTIVE | RANDOM | AUROC | 0.000 | — | — |
| C2 | CROP | UNASKED | ACTIVE | RANDOM | R@1 | -0.001 | — | — |
| C2 | CROP | UNASKED | HALF | SOURCE | Brier | 0.007 | — | — |
| C2 | CROP | UNASKED | HALF | SOURCE | AUROC | 0.034 | — | — |
| C2 | CROP | UNASKED | HALF | SOURCE | R@1 | 0.045 | — | — |
| C2 | DUAL | ALL | REL | SHAM | Brier | 0.014 | — | — |
| C2 | DUAL | ALL | REL | SHAM | AUROC | 0.104 | — | — |
| C2 | DUAL | ALL | REL | SHAM | R@1 | 0.166 | — | — |
| C2 | DUAL | ALL | REL | SOURCE | Brier | -0.154 | — | — |
| C2 | DUAL | ALL | REL | SOURCE | AUROC | 0.066 | — | — |
| C2 | DUAL | ALL | REL | SOURCE | R@1 | 0.153 | — | — |
| C2 | DUAL | ALL | ABS | SOURCE | Brier | -0.094 | — | — |
| C2 | DUAL | ALL | ABS | SOURCE | AUROC | 0.066 | — | — |
| C2 | DUAL | ALL | ABS | SOURCE | R@1 | 0.153 | — | — |
| C2 | DUAL | ALL | ACTIVE | SOURCE | Brier | -0.003 | — | — |
| C2 | DUAL | ALL | ACTIVE | SOURCE | AUROC | 0.056 | — | — |
| C2 | DUAL | ALL | ACTIVE | SOURCE | R@1 | 0.120 | — | — |
| C2 | DUAL | ALL | ACTIVE | HALF | Brier | -0.002 | — | — |
| C2 | DUAL | ALL | ACTIVE | HALF | AUROC | 0.001 | — | — |
| C2 | DUAL | ALL | ACTIVE | HALF | R@1 | 0.004 | — | — |
| C2 | DUAL | ALL | ACTIVE | RANDOM | Brier | -0.002 | — | — |
| C2 | DUAL | ALL | ACTIVE | RANDOM | AUROC | 0.001 | — | — |
| C2 | DUAL | ALL | ACTIVE | RANDOM | R@1 | 0.005 | — | — |
| C2 | DUAL | ALL | HALF | SOURCE | Brier | -0.002 | — | — |
| C2 | DUAL | ALL | HALF | SOURCE | AUROC | 0.055 | — | — |
| C2 | DUAL | ALL | HALF | SOURCE | R@1 | 0.116 | — | — |
| C2 | DUAL | UNASKED | REL | SHAM | Brier | 0.015 | — | — |
| C2 | DUAL | UNASKED | REL | SHAM | AUROC | 0.101 | — | — |
| C2 | DUAL | UNASKED | REL | SHAM | R@1 | 0.162 | — | — |
| C2 | DUAL | UNASKED | REL | SOURCE | Brier | -0.155 | — | — |
| C2 | DUAL | UNASKED | REL | SOURCE | AUROC | 0.064 | — | — |
| C2 | DUAL | UNASKED | REL | SOURCE | R@1 | 0.150 | — | — |
| C2 | DUAL | UNASKED | ABS | SOURCE | Brier | -0.095 | — | — |
| C2 | DUAL | UNASKED | ABS | SOURCE | AUROC | 0.064 | — | — |
| C2 | DUAL | UNASKED | ABS | SOURCE | R@1 | 0.150 | — | — |
| C2 | DUAL | UNASKED | ACTIVE | SOURCE | Brier | -0.004 | — | — |
| C2 | DUAL | UNASKED | ACTIVE | SOURCE | AUROC | 0.054 | — | — |
| C2 | DUAL | UNASKED | ACTIVE | SOURCE | R@1 | 0.116 | — | — |
| C2 | DUAL | UNASKED | ACTIVE | HALF | Brier | -0.002 | — | — |
| C2 | DUAL | UNASKED | ACTIVE | HALF | AUROC | 0.001 | — | — |
| C2 | DUAL | UNASKED | ACTIVE | HALF | R@1 | 0.004 | — | — |
| C2 | DUAL | UNASKED | ACTIVE | RANDOM | Brier | -0.002 | — | — |
| C2 | DUAL | UNASKED | ACTIVE | RANDOM | AUROC | 0.001 | — | — |
| C2 | DUAL | UNASKED | ACTIVE | RANDOM | R@1 | 0.005 | — | — |
| C2 | DUAL | UNASKED | HALF | SOURCE | Brier | -0.002 | — | — |
| C2 | DUAL | UNASKED | HALF | SOURCE | AUROC | 0.053 | — | — |
| C2 | DUAL | UNASKED | HALF | SOURCE | R@1 | 0.112 | — | — |
| C3 | CROP | ALL | REL | SHAM | Brier | 0.030 | 0.016 | 0.047 |
| C3 | CROP | ALL | REL | SHAM | AUROC | 0.127 | 0.059 | 0.216 |
| C3 | CROP | ALL | REL | SHAM | R@1 | 0.179 | 0.070 | 0.313 |
| C3 | CROP | ALL | REL | SOURCE | Brier | 0.027 | -0.000 | 0.052 |
| C3 | CROP | ALL | REL | SOURCE | AUROC | -0.073 | -0.142 | 0.028 |
| C3 | CROP | ALL | REL | SOURCE | R@1 | -0.067 | -0.139 | 0.046 |
| C3 | CROP | ALL | ABS | SOURCE | Brier | -0.011 | -0.057 | 0.037 |
| C3 | CROP | ALL | ABS | SOURCE | AUROC | -0.073 | -0.142 | 0.028 |
| C3 | CROP | ALL | ABS | SOURCE | R@1 | -0.067 | -0.139 | 0.046 |
| C3 | CROP | ALL | ACTIVE | SOURCE | Brier | 0.078 | 0.064 | 0.091 |
| C3 | CROP | ALL | ACTIVE | SOURCE | AUROC | -0.001 | -0.044 | 0.060 |
| C3 | CROP | ALL | ACTIVE | SOURCE | R@1 | 0.028 | -0.028 | 0.106 |
| C3 | CROP | ALL | ACTIVE | HALF | Brier | 0.005 | 0.002 | 0.008 |
| C3 | CROP | ALL | ACTIVE | HALF | AUROC | -0.003 | -0.007 | -0.001 |
| C3 | CROP | ALL | ACTIVE | HALF | R@1 | -0.012 | -0.021 | -0.003 |
| C3 | CROP | ALL | ACTIVE | RANDOM | Brier | 0.002 | -0.001 | 0.005 |
| C3 | CROP | ALL | ACTIVE | RANDOM | AUROC | -0.000 | -0.007 | 0.005 |
| C3 | CROP | ALL | ACTIVE | RANDOM | R@1 | 0.001 | -0.009 | 0.010 |
| C3 | CROP | ALL | HALF | SOURCE | Brier | 0.073 | 0.058 | 0.086 |
| C3 | CROP | ALL | HALF | SOURCE | AUROC | 0.003 | -0.041 | 0.064 |
| C3 | CROP | ALL | HALF | SOURCE | R@1 | 0.040 | -0.009 | 0.112 |
| C3 | CROP | UNASKED | REL | SHAM | Brier | 0.031 | 0.017 | 0.050 |
| C3 | CROP | UNASKED | REL | SHAM | AUROC | 0.131 | 0.064 | 0.218 |
| C3 | CROP | UNASKED | REL | SHAM | R@1 | 0.186 | 0.074 | 0.321 |
| C3 | CROP | UNASKED | REL | SOURCE | Brier | 0.028 | 0.000 | 0.053 |
| C3 | CROP | UNASKED | REL | SOURCE | AUROC | -0.071 | -0.141 | 0.028 |
| C3 | CROP | UNASKED | REL | SOURCE | R@1 | -0.060 | -0.132 | 0.052 |
| C3 | CROP | UNASKED | ABS | SOURCE | Brier | -0.012 | -0.058 | 0.036 |
| C3 | CROP | UNASKED | ABS | SOURCE | AUROC | -0.071 | -0.141 | 0.028 |
| C3 | CROP | UNASKED | ABS | SOURCE | R@1 | -0.060 | -0.132 | 0.052 |
| C3 | CROP | UNASKED | ACTIVE | SOURCE | Brier | 0.077 | 0.064 | 0.090 |
| C3 | CROP | UNASKED | ACTIVE | SOURCE | AUROC | -0.002 | -0.045 | 0.060 |
| C3 | CROP | UNASKED | ACTIVE | SOURCE | R@1 | 0.029 | -0.029 | 0.108 |
| C3 | CROP | UNASKED | ACTIVE | HALF | Brier | 0.005 | 0.002 | 0.008 |
| C3 | CROP | UNASKED | ACTIVE | HALF | AUROC | -0.003 | -0.007 | -0.001 |
| C3 | CROP | UNASKED | ACTIVE | HALF | R@1 | -0.012 | -0.022 | -0.003 |
| C3 | CROP | UNASKED | ACTIVE | RANDOM | Brier | 0.002 | -0.001 | 0.005 |
| C3 | CROP | UNASKED | ACTIVE | RANDOM | AUROC | -0.001 | -0.007 | 0.004 |
| C3 | CROP | UNASKED | ACTIVE | RANDOM | R@1 | -0.001 | -0.009 | 0.007 |
| C3 | CROP | UNASKED | HALF | SOURCE | Brier | 0.072 | 0.058 | 0.085 |
| C3 | CROP | UNASKED | HALF | SOURCE | AUROC | 0.002 | -0.043 | 0.064 |
| C3 | CROP | UNASKED | HALF | SOURCE | R@1 | 0.042 | -0.009 | 0.114 |
| C3 | DUAL | ALL | REL | SHAM | Brier | 0.020 | 0.008 | 0.037 |
| C3 | DUAL | ALL | REL | SHAM | AUROC | 0.042 | -0.025 | 0.133 |
| C3 | DUAL | ALL | REL | SHAM | R@1 | 0.142 | 0.042 | 0.276 |
| C3 | DUAL | ALL | REL | SOURCE | Brier | 0.003 | -0.023 | 0.027 |
| C3 | DUAL | ALL | REL | SOURCE | AUROC | -0.141 | -0.220 | -0.040 |
| C3 | DUAL | ALL | REL | SOURCE | R@1 | -0.092 | -0.187 | 0.027 |
| C3 | DUAL | ALL | ABS | SOURCE | Brier | -0.000 | -0.049 | 0.045 |
| C3 | DUAL | ALL | ABS | SOURCE | AUROC | -0.141 | -0.220 | -0.040 |
| C3 | DUAL | ALL | ABS | SOURCE | R@1 | -0.092 | -0.187 | 0.027 |
| C3 | DUAL | ALL | ACTIVE | SOURCE | Brier | 0.072 | 0.059 | 0.086 |
| C3 | DUAL | ALL | ACTIVE | SOURCE | AUROC | -0.048 | -0.102 | 0.018 |
| C3 | DUAL | ALL | ACTIVE | SOURCE | R@1 | -0.012 | -0.079 | 0.071 |
| C3 | DUAL | ALL | ACTIVE | HALF | Brier | 0.007 | 0.004 | 0.012 |
| C3 | DUAL | ALL | ACTIVE | HALF | AUROC | -0.004 | -0.008 | -0.001 |
| C3 | DUAL | ALL | ACTIVE | HALF | R@1 | -0.002 | -0.010 | 0.006 |
| C3 | DUAL | ALL | ACTIVE | RANDOM | Brier | 0.006 | 0.003 | 0.009 |
| C3 | DUAL | ALL | ACTIVE | RANDOM | AUROC | 0.002 | -0.005 | 0.007 |
| C3 | DUAL | ALL | ACTIVE | RANDOM | R@1 | 0.007 | -0.009 | 0.019 |
| C3 | DUAL | ALL | HALF | SOURCE | Brier | 0.065 | 0.051 | 0.078 |
| C3 | DUAL | ALL | HALF | SOURCE | AUROC | -0.044 | -0.097 | 0.022 |
| C3 | DUAL | ALL | HALF | SOURCE | R@1 | -0.010 | -0.074 | 0.071 |
| C3 | DUAL | UNASKED | REL | SHAM | Brier | 0.022 | 0.009 | 0.040 |
| C3 | DUAL | UNASKED | REL | SHAM | AUROC | 0.043 | -0.024 | 0.134 |
| C3 | DUAL | UNASKED | REL | SHAM | R@1 | 0.148 | 0.047 | 0.281 |
| C3 | DUAL | UNASKED | REL | SOURCE | Brier | 0.003 | -0.023 | 0.027 |
| C3 | DUAL | UNASKED | REL | SOURCE | AUROC | -0.142 | -0.223 | -0.041 |
| C3 | DUAL | UNASKED | REL | SOURCE | R@1 | -0.085 | -0.183 | 0.033 |
| C3 | DUAL | UNASKED | ABS | SOURCE | Brier | -0.002 | -0.052 | 0.044 |
| C3 | DUAL | UNASKED | ABS | SOURCE | AUROC | -0.142 | -0.223 | -0.041 |
| C3 | DUAL | UNASKED | ABS | SOURCE | R@1 | -0.085 | -0.183 | 0.033 |
| C3 | DUAL | UNASKED | ACTIVE | SOURCE | Brier | 0.071 | 0.058 | 0.084 |
| C3 | DUAL | UNASKED | ACTIVE | SOURCE | AUROC | -0.051 | -0.107 | 0.016 |
| C3 | DUAL | UNASKED | ACTIVE | SOURCE | R@1 | -0.017 | -0.083 | 0.067 |
| C3 | DUAL | UNASKED | ACTIVE | HALF | Brier | 0.007 | 0.003 | 0.012 |
| C3 | DUAL | UNASKED | ACTIVE | HALF | AUROC | -0.005 | -0.009 | -0.001 |
| C3 | DUAL | UNASKED | ACTIVE | HALF | R@1 | -0.003 | -0.013 | 0.007 |
| C3 | DUAL | UNASKED | ACTIVE | RANDOM | Brier | 0.006 | 0.003 | 0.009 |
| C3 | DUAL | UNASKED | ACTIVE | RANDOM | AUROC | 0.001 | -0.005 | 0.006 |
| C3 | DUAL | UNASKED | ACTIVE | RANDOM | R@1 | 0.006 | -0.011 | 0.019 |
| C3 | DUAL | UNASKED | HALF | SOURCE | Brier | 0.064 | 0.050 | 0.077 |
| C3 | DUAL | UNASKED | HALF | SOURCE | AUROC | -0.046 | -0.101 | 0.020 |
| C3 | DUAL | UNASKED | HALF | SOURCE | R@1 | -0.013 | -0.077 | 0.067 |
| C4 | CROP | ALL | REL | SHAM | Brier | 0.030 | 0.016 | 0.047 |
| C4 | CROP | ALL | REL | SHAM | AUROC | 0.127 | 0.059 | 0.216 |
| C4 | CROP | ALL | REL | SHAM | R@1 | 0.179 | 0.070 | 0.313 |
| C4 | CROP | ALL | REL | SOURCE | Brier | 0.224 | 0.166 | 0.297 |
| C4 | CROP | ALL | REL | SOURCE | AUROC | 0.025 | -0.017 | 0.078 |
| C4 | CROP | ALL | REL | SOURCE | R@1 | 0.044 | 0.003 | 0.093 |
| C4 | CROP | ALL | ABS | SOURCE | Brier | 0.186 | 0.105 | 0.287 |
| C4 | CROP | ALL | ABS | SOURCE | AUROC | 0.025 | -0.017 | 0.078 |
| C4 | CROP | ALL | ABS | SOURCE | R@1 | 0.044 | 0.003 | 0.093 |
| C4 | CROP | ALL | ACTIVE | SOURCE | Brier | 0.215 | 0.177 | 0.265 |
| C4 | CROP | ALL | ACTIVE | SOURCE | AUROC | 0.039 | -0.003 | 0.089 |
| C4 | CROP | ALL | ACTIVE | SOURCE | R@1 | 0.048 | 0.011 | 0.098 |
| C4 | CROP | ALL | ACTIVE | HALF | Brier | 0.037 | 0.028 | 0.049 |
| C4 | CROP | ALL | ACTIVE | HALF | AUROC | 0.002 | -0.000 | 0.006 |
| C4 | CROP | ALL | ACTIVE | HALF | R@1 | 0.002 | -0.004 | 0.008 |
| C4 | CROP | ALL | ACTIVE | RANDOM | Brier | 0.016 | 0.010 | 0.022 |
| C4 | CROP | ALL | ACTIVE | RANDOM | AUROC | 0.004 | 0.000 | 0.010 |
| C4 | CROP | ALL | ACTIVE | RANDOM | R@1 | 0.001 | -0.006 | 0.010 |
| C4 | CROP | ALL | HALF | SOURCE | Brier | 0.178 | 0.149 | 0.216 |
| C4 | CROP | ALL | HALF | SOURCE | AUROC | 0.036 | -0.005 | 0.085 |
| C4 | CROP | ALL | HALF | SOURCE | R@1 | 0.046 | 0.012 | 0.096 |
| C4 | CROP | UNASKED | REL | SHAM | Brier | 0.029 | 0.016 | 0.046 |
| C4 | CROP | UNASKED | REL | SHAM | AUROC | 0.127 | 0.060 | 0.214 |
| C4 | CROP | UNASKED | REL | SHAM | R@1 | 0.182 | 0.071 | 0.311 |
| C4 | CROP | UNASKED | REL | SOURCE | Brier | 0.222 | 0.164 | 0.293 |
| C4 | CROP | UNASKED | REL | SOURCE | AUROC | 0.025 | -0.017 | 0.074 |
| C4 | CROP | UNASKED | REL | SOURCE | R@1 | 0.048 | 0.005 | 0.093 |
| C4 | CROP | UNASKED | ABS | SOURCE | Brier | 0.183 | 0.103 | 0.284 |
| C4 | CROP | UNASKED | ABS | SOURCE | AUROC | 0.025 | -0.017 | 0.074 |
| C4 | CROP | UNASKED | ABS | SOURCE | R@1 | 0.048 | 0.005 | 0.093 |
| C4 | CROP | UNASKED | ACTIVE | SOURCE | Brier | 0.212 | 0.175 | 0.261 |
| C4 | CROP | UNASKED | ACTIVE | SOURCE | AUROC | 0.038 | -0.004 | 0.086 |
| C4 | CROP | UNASKED | ACTIVE | SOURCE | R@1 | 0.054 | 0.014 | 0.101 |
| C4 | CROP | UNASKED | ACTIVE | HALF | Brier | 0.037 | 0.028 | 0.048 |
| C4 | CROP | UNASKED | ACTIVE | HALF | AUROC | 0.003 | 0.000 | 0.006 |
| C4 | CROP | UNASKED | ACTIVE | HALF | R@1 | 0.003 | -0.005 | 0.011 |
| C4 | CROP | UNASKED | ACTIVE | RANDOM | Brier | 0.016 | 0.010 | 0.022 |
| C4 | CROP | UNASKED | ACTIVE | RANDOM | AUROC | 0.004 | 0.000 | 0.009 |
| C4 | CROP | UNASKED | ACTIVE | RANDOM | R@1 | 0.002 | -0.006 | 0.013 |
| C4 | CROP | UNASKED | HALF | SOURCE | Brier | 0.176 | 0.147 | 0.213 |
| C4 | CROP | UNASKED | HALF | SOURCE | AUROC | 0.035 | -0.006 | 0.082 |
| C4 | CROP | UNASKED | HALF | SOURCE | R@1 | 0.050 | 0.015 | 0.097 |
| C4 | DUAL | ALL | REL | SHAM | Brier | 0.020 | 0.008 | 0.037 |
| C4 | DUAL | ALL | REL | SHAM | AUROC | 0.042 | -0.025 | 0.133 |
| C4 | DUAL | ALL | REL | SHAM | R@1 | 0.142 | 0.042 | 0.276 |
| C4 | DUAL | ALL | REL | SOURCE | Brier | 0.200 | 0.141 | 0.274 |
| C4 | DUAL | ALL | REL | SOURCE | AUROC | -0.043 | -0.085 | 0.012 |
| C4 | DUAL | ALL | REL | SOURCE | R@1 | 0.019 | -0.032 | 0.080 |
| C4 | DUAL | ALL | ABS | SOURCE | Brier | 0.197 | 0.127 | 0.286 |
| C4 | DUAL | ALL | ABS | SOURCE | AUROC | -0.043 | -0.085 | 0.012 |
| C4 | DUAL | ALL | ABS | SOURCE | R@1 | 0.019 | -0.032 | 0.080 |
| C4 | DUAL | ALL | ACTIVE | SOURCE | Brier | 0.193 | 0.155 | 0.243 |
| C4 | DUAL | ALL | ACTIVE | SOURCE | AUROC | -0.026 | -0.066 | 0.027 |
| C4 | DUAL | ALL | ACTIVE | SOURCE | R@1 | 0.031 | -0.008 | 0.083 |
| C4 | DUAL | ALL | ACTIVE | HALF | Brier | 0.022 | 0.013 | 0.033 |
| C4 | DUAL | ALL | ACTIVE | HALF | AUROC | -0.002 | -0.007 | 0.001 |
| C4 | DUAL | ALL | ACTIVE | HALF | R@1 | 0.007 | -0.002 | 0.021 |
| C4 | DUAL | ALL | ACTIVE | RANDOM | Brier | 0.005 | -0.001 | 0.011 |
| C4 | DUAL | ALL | ACTIVE | RANDOM | AUROC | 0.001 | -0.006 | 0.008 |
| C4 | DUAL | ALL | ACTIVE | RANDOM | R@1 | 0.009 | -0.001 | 0.024 |
| C4 | DUAL | ALL | HALF | SOURCE | Brier | 0.171 | 0.141 | 0.209 |
| C4 | DUAL | ALL | HALF | SOURCE | AUROC | -0.024 | -0.064 | 0.029 |
| C4 | DUAL | ALL | HALF | SOURCE | R@1 | 0.025 | -0.010 | 0.072 |
| C4 | DUAL | UNASKED | REL | SHAM | Brier | 0.020 | 0.008 | 0.036 |
| C4 | DUAL | UNASKED | REL | SHAM | AUROC | 0.042 | -0.025 | 0.131 |
| C4 | DUAL | UNASKED | REL | SHAM | R@1 | 0.142 | 0.044 | 0.273 |
| C4 | DUAL | UNASKED | REL | SOURCE | Brier | 0.198 | 0.141 | 0.271 |
| C4 | DUAL | UNASKED | REL | SOURCE | AUROC | -0.043 | -0.085 | 0.008 |
| C4 | DUAL | UNASKED | REL | SOURCE | R@1 | 0.019 | -0.029 | 0.076 |
| C4 | DUAL | UNASKED | ABS | SOURCE | Brier | 0.195 | 0.126 | 0.283 |
| C4 | DUAL | UNASKED | ABS | SOURCE | AUROC | -0.043 | -0.085 | 0.008 |
| C4 | DUAL | UNASKED | ABS | SOURCE | R@1 | 0.019 | -0.029 | 0.076 |
| C4 | DUAL | UNASKED | ACTIVE | SOURCE | Brier | 0.191 | 0.154 | 0.239 |
| C4 | DUAL | UNASKED | ACTIVE | SOURCE | AUROC | -0.027 | -0.067 | 0.023 |
| C4 | DUAL | UNASKED | ACTIVE | SOURCE | R@1 | 0.028 | -0.007 | 0.078 |
| C4 | DUAL | UNASKED | ACTIVE | HALF | Brier | 0.022 | 0.013 | 0.033 |
| C4 | DUAL | UNASKED | ACTIVE | HALF | AUROC | -0.002 | -0.007 | 0.001 |
| C4 | DUAL | UNASKED | ACTIVE | HALF | R@1 | 0.004 | -0.006 | 0.020 |
| C4 | DUAL | UNASKED | ACTIVE | RANDOM | Brier | 0.005 | -0.001 | 0.011 |
| C4 | DUAL | UNASKED | ACTIVE | RANDOM | AUROC | 0.000 | -0.006 | 0.006 |
| C4 | DUAL | UNASKED | ACTIVE | RANDOM | R@1 | 0.007 | -0.003 | 0.021 |
| C4 | DUAL | UNASKED | HALF | SOURCE | Brier | 0.169 | 0.140 | 0.206 |
| C4 | DUAL | UNASKED | HALF | SOURCE | AUROC | -0.024 | -0.063 | 0.025 |
| C4 | DUAL | UNASKED | HALF | SOURCE | R@1 | 0.024 | -0.007 | 0.068 |
| C5 | CROP | ALL | REL | SHAM | Brier | 0.012 | — | — |
| C5 | CROP | ALL | REL | SHAM | AUROC | 0.089 | — | — |
| C5 | CROP | ALL | REL | SHAM | R@1 | 0.059 | — | — |
| C5 | CROP | ALL | REL | SOURCE | Brier | -0.092 | — | — |
| C5 | CROP | ALL | REL | SOURCE | AUROC | -0.086 | — | — |
| C5 | CROP | ALL | REL | SOURCE | R@1 | -0.109 | — | — |
| C5 | CROP | ALL | ABS | SOURCE | Brier | -0.206 | — | — |
| C5 | CROP | ALL | ABS | SOURCE | AUROC | -0.086 | — | — |
| C5 | CROP | ALL | ABS | SOURCE | R@1 | -0.109 | — | — |
| C5 | CROP | ALL | ACTIVE | SOURCE | Brier | 0.012 | — | — |
| C5 | CROP | ALL | ACTIVE | SOURCE | AUROC | -0.007 | — | — |
| C5 | CROP | ALL | ACTIVE | SOURCE | R@1 | 0.005 | — | — |
| C5 | CROP | ALL | ACTIVE | HALF | Brier | 0.000 | — | — |
| C5 | CROP | ALL | ACTIVE | HALF | AUROC | 0.001 | — | — |
| C5 | CROP | ALL | ACTIVE | HALF | R@1 | 0.004 | — | — |
| C5 | CROP | ALL | ACTIVE | RANDOM | Brier | 0.000 | — | — |
| C5 | CROP | ALL | ACTIVE | RANDOM | AUROC | 0.000 | — | — |
| C5 | CROP | ALL | ACTIVE | RANDOM | R@1 | 0.001 | — | — |
| C5 | CROP | ALL | HALF | SOURCE | Brier | 0.012 | — | — |
| C5 | CROP | ALL | HALF | SOURCE | AUROC | -0.008 | — | — |
| C5 | CROP | ALL | HALF | SOURCE | R@1 | 0.001 | — | — |
| C5 | CROP | UNASKED | REL | SHAM | Brier | 0.012 | — | — |
| C5 | CROP | UNASKED | REL | SHAM | AUROC | 0.077 | — | — |
| C5 | CROP | UNASKED | REL | SHAM | R@1 | 0.046 | — | — |
| C5 | CROP | UNASKED | REL | SOURCE | Brier | -0.092 | — | — |
| C5 | CROP | UNASKED | REL | SOURCE | AUROC | -0.093 | — | — |
| C5 | CROP | UNASKED | REL | SOURCE | R@1 | -0.121 | — | — |
| C5 | CROP | UNASKED | ABS | SOURCE | Brier | -0.207 | — | — |
| C5 | CROP | UNASKED | ABS | SOURCE | AUROC | -0.093 | — | — |
| C5 | CROP | UNASKED | ABS | SOURCE | R@1 | -0.121 | — | — |
| C5 | CROP | UNASKED | ACTIVE | SOURCE | Brier | 0.011 | — | — |
| C5 | CROP | UNASKED | ACTIVE | SOURCE | AUROC | -0.011 | — | — |
| C5 | CROP | UNASKED | ACTIVE | SOURCE | R@1 | -0.001 | — | — |
| C5 | CROP | UNASKED | ACTIVE | HALF | Brier | 0.000 | — | — |
| C5 | CROP | UNASKED | ACTIVE | HALF | AUROC | 0.002 | — | — |
| C5 | CROP | UNASKED | ACTIVE | HALF | R@1 | 0.004 | — | — |
| C5 | CROP | UNASKED | ACTIVE | RANDOM | Brier | 0.000 | — | — |
| C5 | CROP | UNASKED | ACTIVE | RANDOM | AUROC | 0.001 | — | — |
| C5 | CROP | UNASKED | ACTIVE | RANDOM | R@1 | 0.003 | — | — |
| C5 | CROP | UNASKED | HALF | SOURCE | Brier | 0.011 | — | — |
| C5 | CROP | UNASKED | HALF | SOURCE | AUROC | -0.013 | — | — |
| C5 | CROP | UNASKED | HALF | SOURCE | R@1 | -0.005 | — | — |
| C5 | DUAL | ALL | REL | SHAM | Brier | 0.014 | — | — |
| C5 | DUAL | ALL | REL | SHAM | AUROC | 0.104 | — | — |
| C5 | DUAL | ALL | REL | SHAM | R@1 | 0.166 | — | — |
| C5 | DUAL | ALL | REL | SOURCE | Brier | -0.135 | — | — |
| C5 | DUAL | ALL | REL | SOURCE | AUROC | -0.062 | — | — |
| C5 | DUAL | ALL | REL | SOURCE | R@1 | -0.013 | — | — |
| C5 | DUAL | ALL | ABS | SOURCE | Brier | -0.075 | — | — |
| C5 | DUAL | ALL | ABS | SOURCE | AUROC | -0.062 | — | — |
| C5 | DUAL | ALL | ABS | SOURCE | R@1 | -0.013 | — | — |
| C5 | DUAL | ALL | ACTIVE | SOURCE | Brier | -0.000 | — | — |
| C5 | DUAL | ALL | ACTIVE | SOURCE | AUROC | -0.014 | — | — |
| C5 | DUAL | ALL | ACTIVE | SOURCE | R@1 | 0.017 | — | — |
| C5 | DUAL | ALL | ACTIVE | HALF | Brier | -0.001 | — | — |
| C5 | DUAL | ALL | ACTIVE | HALF | AUROC | 0.000 | — | — |
| C5 | DUAL | ALL | ACTIVE | HALF | R@1 | -0.003 | — | — |
| C5 | DUAL | ALL | ACTIVE | RANDOM | Brier | -0.001 | — | — |
| C5 | DUAL | ALL | ACTIVE | RANDOM | AUROC | 0.001 | — | — |
| C5 | DUAL | ALL | ACTIVE | RANDOM | R@1 | -0.005 | — | — |
| C5 | DUAL | ALL | HALF | SOURCE | Brier | 0.001 | — | — |
| C5 | DUAL | ALL | HALF | SOURCE | AUROC | -0.014 | — | — |
| C5 | DUAL | ALL | HALF | SOURCE | R@1 | 0.020 | — | — |
| C5 | DUAL | UNASKED | REL | SHAM | Brier | 0.015 | — | — |
| C5 | DUAL | UNASKED | REL | SHAM | AUROC | 0.102 | — | — |
| C5 | DUAL | UNASKED | REL | SHAM | R@1 | 0.162 | — | — |
| C5 | DUAL | UNASKED | REL | SOURCE | Brier | -0.135 | — | — |
| C5 | DUAL | UNASKED | REL | SOURCE | AUROC | -0.063 | — | — |
| C5 | DUAL | UNASKED | REL | SOURCE | R@1 | -0.016 | — | — |
| C5 | DUAL | UNASKED | ABS | SOURCE | Brier | -0.075 | — | — |
| C5 | DUAL | UNASKED | ABS | SOURCE | AUROC | -0.063 | — | — |
| C5 | DUAL | UNASKED | ABS | SOURCE | R@1 | -0.016 | — | — |
| C5 | DUAL | UNASKED | ACTIVE | SOURCE | Brier | -0.001 | — | — |
| C5 | DUAL | UNASKED | ACTIVE | SOURCE | AUROC | -0.014 | — | — |
| C5 | DUAL | UNASKED | ACTIVE | SOURCE | R@1 | 0.015 | — | — |
| C5 | DUAL | UNASKED | ACTIVE | HALF | Brier | -0.001 | — | — |
| C5 | DUAL | UNASKED | ACTIVE | HALF | AUROC | 0.000 | — | — |
| C5 | DUAL | UNASKED | ACTIVE | HALF | R@1 | -0.003 | — | — |
| C5 | DUAL | UNASKED | ACTIVE | RANDOM | Brier | -0.001 | — | — |
| C5 | DUAL | UNASKED | ACTIVE | RANDOM | AUROC | 0.001 | — | — |
| C5 | DUAL | UNASKED | ACTIVE | RANDOM | R@1 | -0.005 | — | — |
| C5 | DUAL | UNASKED | HALF | SOURCE | Brier | 0.000 | — | — |
| C5 | DUAL | UNASKED | HALF | SOURCE | AUROC | -0.014 | — | — |
| C5 | DUAL | UNASKED | HALF | SOURCE | R@1 | 0.017 | — | — |
| C6 | CROP | ALL | REL | SHAM | Brier | 0.001 | 0.000 | 0.002 |
| C6 | CROP | ALL | REL | SHAM | AUROC | -0.024 | -0.064 | 0.062 |
| C6 | CROP | ALL | REL | SHAM | R@1 | 0.000 | -0.118 | 0.050 |
| C6 | CROP | ALL | REL | SOURCE | Brier | -0.146 | -0.263 | -0.075 |
| C6 | CROP | ALL | REL | SOURCE | AUROC | -0.227 | -0.306 | -0.167 |
| C6 | CROP | ALL | REL | SOURCE | R@1 | -0.221 | -0.350 | -0.175 |
| C6 | CROP | ALL | ABS | SOURCE | Brier | -0.149 | -0.228 | -0.061 |
| C6 | CROP | ALL | ABS | SOURCE | AUROC | -0.227 | -0.306 | -0.167 |
| C6 | CROP | ALL | ABS | SOURCE | R@1 | -0.221 | -0.350 | -0.175 |
| C6 | CROP | ALL | ACTIVE | SOURCE | Brier | 0.004 | -0.027 | 0.023 |
| C6 | CROP | ALL | ACTIVE | SOURCE | AUROC | -0.096 | -0.287 | -0.024 |
| C6 | CROP | ALL | ACTIVE | SOURCE | R@1 | -0.117 | -0.300 | -0.025 |
| C6 | CROP | ALL | ACTIVE | HALF | Brier | 0.014 | -0.006 | 0.034 |
| C6 | CROP | ALL | ACTIVE | HALF | AUROC | 0.058 | 0.000 | 0.111 |
| C6 | CROP | ALL | ACTIVE | HALF | R@1 | 0.026 | -0.059 | 0.075 |
| C6 | CROP | ALL | ACTIVE | RANDOM | Brier | 0.007 | -0.009 | 0.028 |
| C6 | CROP | ALL | ACTIVE | RANDOM | AUROC | 0.059 | 0.000 | 0.113 |
| C6 | CROP | ALL | ACTIVE | RANDOM | R@1 | 0.026 | -0.059 | 0.075 |
| C6 | CROP | ALL | HALF | SOURCE | Brier | -0.010 | -0.047 | 0.013 |
| C6 | CROP | ALL | HALF | SOURCE | AUROC | -0.154 | -0.287 | -0.024 |
| C6 | CROP | ALL | HALF | SOURCE | R@1 | -0.143 | -0.300 | -0.059 |
| C6 | CROP | UNASKED | REL | SHAM | Brier | 0.003 | 0.001 | 0.006 |
| C6 | CROP | UNASKED | REL | SHAM | AUROC | -0.023 | -0.052 | 0.039 |
| C6 | CROP | UNASKED | REL | SHAM | R@1 | 0.013 | -0.059 | 0.051 |
| C6 | CROP | UNASKED | REL | SOURCE | Brier | -0.145 | -0.260 | -0.074 |
| C6 | CROP | UNASKED | REL | SOURCE | AUROC | -0.222 | -0.349 | -0.150 |
| C6 | CROP | UNASKED | REL | SOURCE | R@1 | -0.200 | -0.421 | -0.118 |
| C6 | CROP | UNASKED | ABS | SOURCE | Brier | -0.148 | -0.228 | -0.060 |
| C6 | CROP | UNASKED | ABS | SOURCE | AUROC | -0.222 | -0.349 | -0.150 |
| C6 | CROP | UNASKED | ABS | SOURCE | R@1 | -0.200 | -0.421 | -0.118 |
| C6 | CROP | UNASKED | ACTIVE | SOURCE | Brier | 0.004 | -0.026 | 0.023 |
| C6 | CROP | UNASKED | ACTIVE | SOURCE | AUROC | -0.102 | -0.329 | -0.015 |
| C6 | CROP | UNASKED | ACTIVE | SOURCE | R@1 | -0.120 | -0.368 | 0.000 |
| C6 | CROP | UNASKED | ACTIVE | HALF | Brier | 0.014 | -0.006 | 0.034 |
| C6 | CROP | UNASKED | ACTIVE | HALF | AUROC | 0.047 | 0.000 | 0.090 |
| C6 | CROP | UNASKED | ACTIVE | HALF | R@1 | 0.027 | -0.059 | 0.077 |
| C6 | CROP | UNASKED | ACTIVE | RANDOM | Brier | 0.007 | -0.009 | 0.028 |
| C6 | CROP | UNASKED | ACTIVE | RANDOM | AUROC | 0.049 | 0.000 | 0.093 |
| C6 | CROP | UNASKED | ACTIVE | RANDOM | R@1 | 0.027 | -0.059 | 0.077 |
| C6 | CROP | UNASKED | HALF | SOURCE | Brier | -0.009 | -0.047 | 0.013 |
| C6 | CROP | UNASKED | HALF | SOURCE | AUROC | -0.149 | -0.329 | -0.016 |
| C6 | CROP | UNASKED | HALF | SOURCE | R@1 | -0.147 | -0.368 | -0.059 |
| C6 | DUAL | ALL | REL | SHAM | Brier | 0.001 | 0.000 | 0.002 |
| C6 | DUAL | ALL | REL | SHAM | AUROC | -0.023 | -0.099 | 0.099 |
| C6 | DUAL | ALL | REL | SHAM | R@1 | 0.013 | 0.000 | 0.025 |
| C6 | DUAL | ALL | REL | SOURCE | Brier | -0.156 | -0.264 | -0.086 |
| C6 | DUAL | ALL | REL | SOURCE | AUROC | -0.213 | -0.245 | -0.126 |
| C6 | DUAL | ALL | REL | SOURCE | R@1 | -0.208 | -0.350 | -0.118 |
| C6 | DUAL | ALL | ABS | SOURCE | Brier | -0.107 | -0.171 | -0.037 |
| C6 | DUAL | ALL | ABS | SOURCE | AUROC | -0.213 | -0.245 | -0.126 |
| C6 | DUAL | ALL | ABS | SOURCE | R@1 | -0.208 | -0.350 | -0.118 |
| C6 | DUAL | ALL | ACTIVE | SOURCE | Brier | -0.002 | -0.040 | 0.020 |
| C6 | DUAL | ALL | ACTIVE | SOURCE | AUROC | -0.137 | -0.226 | 0.007 |
| C6 | DUAL | ALL | ACTIVE | SOURCE | R@1 | -0.182 | -0.350 | -0.059 |
| C6 | DUAL | ALL | ACTIVE | HALF | Brier | 0.010 | 0.006 | 0.013 |
| C6 | DUAL | ALL | ACTIVE | HALF | AUROC | 0.010 | 0.000 | 0.015 |
| C6 | DUAL | ALL | ACTIVE | HALF | R@1 | 0.000 | -0.025 | 0.059 |
| C6 | DUAL | ALL | ACTIVE | RANDOM | Brier | 0.002 | -0.005 | 0.009 |
| C6 | DUAL | ALL | ACTIVE | RANDOM | AUROC | 0.003 | 0.001 | 0.006 |
| C6 | DUAL | ALL | ACTIVE | RANDOM | R@1 | 0.013 | 0.000 | 0.059 |
| C6 | DUAL | ALL | HALF | SOURCE | Brier | -0.011 | -0.047 | 0.011 |
| C6 | DUAL | ALL | HALF | SOURCE | AUROC | -0.146 | -0.226 | -0.002 |
| C6 | DUAL | ALL | HALF | SOURCE | R@1 | -0.182 | -0.350 | -0.118 |
| C6 | DUAL | UNASKED | REL | SHAM | Brier | 0.004 | 0.002 | 0.006 |
| C6 | DUAL | UNASKED | REL | SHAM | AUROC | -0.018 | -0.099 | 0.099 |
| C6 | DUAL | UNASKED | REL | SHAM | R@1 | 0.013 | 0.000 | 0.026 |
| C6 | DUAL | UNASKED | REL | SOURCE | Brier | -0.153 | -0.259 | -0.085 |
| C6 | DUAL | UNASKED | REL | SOURCE | AUROC | -0.201 | -0.245 | -0.119 |
| C6 | DUAL | UNASKED | REL | SOURCE | R@1 | -0.197 | -0.350 | -0.118 |
| C6 | DUAL | UNASKED | ABS | SOURCE | Brier | -0.105 | -0.170 | -0.036 |
| C6 | DUAL | UNASKED | ABS | SOURCE | AUROC | -0.201 | -0.245 | -0.119 |
| C6 | DUAL | UNASKED | ABS | SOURCE | R@1 | -0.197 | -0.350 | -0.118 |
| C6 | DUAL | UNASKED | ACTIVE | SOURCE | Brier | -0.001 | -0.038 | 0.020 |
| C6 | DUAL | UNASKED | ACTIVE | SOURCE | AUROC | -0.127 | -0.226 | 0.014 |
| C6 | DUAL | UNASKED | ACTIVE | SOURCE | R@1 | -0.171 | -0.350 | -0.059 |
| C6 | DUAL | UNASKED | ACTIVE | HALF | Brier | 0.010 | 0.006 | 0.013 |
| C6 | DUAL | UNASKED | ACTIVE | HALF | AUROC | 0.009 | 0.000 | 0.013 |
| C6 | DUAL | UNASKED | ACTIVE | HALF | R@1 | 0.000 | -0.026 | 0.059 |
| C6 | DUAL | UNASKED | ACTIVE | RANDOM | Brier | 0.002 | -0.004 | 0.009 |
| C6 | DUAL | UNASKED | ACTIVE | RANDOM | AUROC | 0.002 | -0.001 | 0.006 |
| C6 | DUAL | UNASKED | ACTIVE | RANDOM | R@1 | 0.013 | 0.000 | 0.059 |
| C6 | DUAL | UNASKED | HALF | SOURCE | Brier | -0.011 | -0.046 | 0.011 |
| C6 | DUAL | UNASKED | HALF | SOURCE | AUROC | -0.135 | -0.226 | 0.005 |
| C6 | DUAL | UNASKED | HALF | SOURCE | R@1 | -0.171 | -0.350 | -0.103 |

| 视路 | 新语义前向样本 | 合并视觉 token | GPU 前向秒 |
|---|---|---|---|
| CROP | 1904 | 190400 | 43.102 |
| DUAL | 1904 | 651434 | 57.810 |
| 灰图 | 3 | 678 | 0.840 |

时间只计该传感器的模型前向；调用粒度、输入 token 与包含磁盘加载和预处理的墙钟需分别衡量。区间按原视频聚类，2000 次、seed 0；KITTI 四视频仅报点估计。全部目标域均用于开发。词袋忽略词序和否定组合。这里评估的是同帧选择。

[预登记](face_word_evidence_protocol_20261201.md) · [逐视频统计及完整区间](face_word_evidence_20261201.json)
