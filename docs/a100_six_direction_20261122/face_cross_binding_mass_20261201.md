# 等幅比较跨句、跨人证据的具体内容

逐值复现 14,038 次原联合与原等权预报。LOW 使用原联合的总权重，HIGH 使用等权的总权重，LEARN/HALF 在相同的 HIGH 幅度混合两种内容。

| 方向 | 切片 | 评价 | 问数 | FLAT | HIGH_JOINT | LOW_FLAT | LOW_JOINT | HALF | LEARN |
|---|---|---|---|---|---|---|---|---|---|
| C1 | ALL | teacher | 883 | 0.381 | 0.394 | 0.375 | 0.377 | 0.383 | 0.381 |
| C1 | ALL | gt | 883 | 0.362 | 0.380 | 0.329 | 0.333 | 0.366 | 0.364 |
| C1 | BOTH_NEW | teacher | 168 | 0.312 | 0.332 | 0.313 | 0.318 | 0.319 | 0.318 |
| C1 | BOTH_NEW | gt | 168 | 0.321 | 0.351 | 0.303 | 0.311 | 0.333 | 0.331 |
| C1 | SUPPORTED | teacher | 701 | 0.357 | 0.373 | 0.352 | 0.354 | 0.360 | 0.357 |
| C1 | SUPPORTED | gt | 701 | 0.318 | 0.339 | 0.279 | 0.283 | 0.323 | 0.321 |
| C2 | ALL | teacher | 5228 | 0.186 | 0.170 | 0.241 | 0.227 | 0.171 | 0.169 |
| C2 | ALL | gt | 5228 | 0.240 | 0.249 | 0.226 | 0.223 | 0.238 | 0.243 |
| C2 | BOTH_NEW | teacher | 196 | 0.153 | 0.154 | 0.183 | 0.177 | 0.148 | 0.148 |
| C2 | BOTH_NEW | gt | 196 | 0.219 | 0.236 | 0.188 | 0.188 | 0.222 | 0.227 |
| C2 | SUPPORTED | teacher | 5186 | 0.185 | 0.169 | 0.240 | 0.226 | 0.171 | 0.169 |
| C2 | SUPPORTED | gt | 5186 | 0.239 | 0.248 | 0.225 | 0.221 | 0.237 | 0.242 |
| C3 | ALL | teacher | 908 | 0.316 | 0.295 | 0.362 | 0.343 | 0.300 | 0.298 |
| C3 | ALL | gt | 908 | 0.392 | 0.362 | 0.431 | 0.409 | 0.371 | 0.368 |
| C3 | BOTH_NEW | teacher | 349 | 0.299 | 0.292 | 0.334 | 0.326 | 0.293 | 0.294 |
| C3 | BOTH_NEW | gt | 349 | 0.377 | 0.366 | 0.405 | 0.396 | 0.368 | 0.369 |
| C3 | SUPPORTED | teacher | 723 | 0.324 | 0.297 | 0.382 | 0.357 | 0.303 | 0.300 |
| C3 | SUPPORTED | gt | 723 | 0.395 | 0.358 | 0.446 | 0.418 | 0.369 | 0.365 |
| C4 | ALL | teacher | 908 | 0.276 | 0.269 | 0.390 | 0.383 | 0.269 | 0.269 |
| C4 | ALL | gt | 908 | 0.343 | 0.335 | 0.433 | 0.425 | 0.335 | 0.336 |
| C4 | BOTH_NEW | teacher | 330 | 0.383 | 0.366 | 0.471 | 0.458 | 0.372 | 0.373 |
| C4 | BOTH_NEW | gt | 330 | 0.433 | 0.422 | 0.506 | 0.495 | 0.426 | 0.427 |
| C4 | SUPPORTED | teacher | 695 | 0.213 | 0.205 | 0.352 | 0.343 | 0.205 | 0.205 |
| C4 | SUPPORTED | gt | 695 | 0.289 | 0.280 | 0.397 | 0.387 | 0.280 | 0.281 |
| C5 | ALL | teacher | 5228 | 0.255 | 0.224 | 0.271 | 0.254 | 0.233 | 0.224 |
| C5 | ALL | gt | 5228 | 0.286 | 0.290 | 0.276 | 0.274 | 0.281 | 0.287 |
| C5 | BOTH_NEW | teacher | 215 | 0.228 | 0.199 | 0.241 | 0.225 | 0.207 | 0.200 |
| C5 | BOTH_NEW | gt | 215 | 0.243 | 0.242 | 0.224 | 0.221 | 0.236 | 0.237 |
| C5 | SUPPORTED | teacher | 5186 | 0.255 | 0.223 | 0.271 | 0.253 | 0.232 | 0.223 |
| C5 | SUPPORTED | gt | 5186 | 0.286 | 0.289 | 0.275 | 0.273 | 0.281 | 0.287 |
| C6 | ALL | teacher | 883 | 0.303 | 0.307 | 0.315 | 0.314 | 0.300 | 0.297 |
| C6 | ALL | gt | 883 | 0.296 | 0.310 | 0.307 | 0.312 | 0.299 | 0.298 |
| C6 | BOTH_NEW | teacher | 212 | 0.281 | 0.279 | 0.282 | 0.280 | 0.277 | 0.277 |
| C6 | BOTH_NEW | gt | 212 | 0.284 | 0.291 | 0.285 | 0.288 | 0.285 | 0.283 |
| C6 | SUPPORTED | teacher | 777 | 0.295 | 0.300 | 0.309 | 0.308 | 0.292 | 0.289 |
| C6 | SUPPORTED | gt | 777 | 0.285 | 0.301 | 0.297 | 0.303 | 0.288 | 0.287 |

| 方向 | 切片 | 评价 | 策略 | 比较 | 问数 | Brier改善 | 95%区间 |
|---|---|---|---|---|---|---|---|
| C1 | ALL | teacher | LOW_JOINT | LOW_FLAT | 883 | -0.001 | -0.01049, 0.00779 |
| C1 | ALL | teacher | HIGH_JOINT | FLAT | 883 | -0.013 | -0.02853, -0.00140 |
| C1 | ALL | teacher | LEARN | FLAT | 883 | -0.000 | -0.00518, 0.00531 |
| C1 | ALL | teacher | LEARN | HALF | 883 | 0.002 | -0.00069, 0.00625 |
| C1 | ALL | gt | LOW_JOINT | LOW_FLAT | 883 | -0.003 | -0.01146, 0.00469 |
| C1 | ALL | gt | HIGH_JOINT | FLAT | 883 | -0.018 | -0.03409, -0.00485 |
| C1 | ALL | gt | LEARN | FLAT | 883 | -0.003 | -0.00755, 0.00277 |
| C1 | ALL | gt | LEARN | HALF | 883 | 0.002 | -0.00210, 0.00668 |
| C1 | BOTH_NEW | teacher | LOW_JOINT | LOW_FLAT | 168 | -0.004 | -0.01212, 0.00318 |
| C1 | BOTH_NEW | teacher | HIGH_JOINT | FLAT | 168 | -0.021 | -0.03821, -0.00429 |
| C1 | BOTH_NEW | teacher | LEARN | FLAT | 168 | -0.006 | -0.01420, 0.00057 |
| C1 | BOTH_NEW | teacher | LEARN | HALF | 168 | 0.001 | -0.00055, 0.00209 |
| C1 | BOTH_NEW | gt | LOW_JOINT | LOW_FLAT | 168 | -0.009 | -0.01509, -0.00271 |
| C1 | BOTH_NEW | gt | HIGH_JOINT | FLAT | 168 | -0.030 | -0.04530, -0.01407 |
| C1 | BOTH_NEW | gt | LEARN | FLAT | 168 | -0.010 | -0.01633, -0.00362 |
| C1 | BOTH_NEW | gt | LEARN | HALF | 168 | 0.002 | 0.00012, 0.00397 |
| C1 | SUPPORTED | teacher | LOW_JOINT | LOW_FLAT | 701 | -0.002 | -0.01305, 0.01000 |
| C1 | SUPPORTED | teacher | HIGH_JOINT | FLAT | 701 | -0.016 | -0.03557, -0.00137 |
| C1 | SUPPORTED | teacher | LEARN | FLAT | 701 | -0.000 | -0.00641, 0.00725 |
| C1 | SUPPORTED | teacher | LEARN | HALF | 701 | 0.002 | -0.00080, 0.00793 |
| C1 | SUPPORTED | gt | LOW_JOINT | LOW_FLAT | 701 | -0.004 | -0.01459, 0.00632 |
| C1 | SUPPORTED | gt | HIGH_JOINT | FLAT | 701 | -0.021 | -0.04310, -0.00514 |
| C1 | SUPPORTED | gt | LEARN | FLAT | 701 | -0.003 | -0.00931, 0.00410 |
| C1 | SUPPORTED | gt | LEARN | HALF | 701 | 0.003 | -0.00262, 0.00854 |
| C2 | ALL | teacher | LOW_JOINT | LOW_FLAT | 5228 | 0.014 | — |
| C2 | ALL | teacher | HIGH_JOINT | FLAT | 5228 | 0.016 | — |
| C2 | ALL | teacher | LEARN | FLAT | 5228 | 0.017 | — |
| C2 | ALL | teacher | LEARN | HALF | 5228 | 0.002 | — |
| C2 | ALL | gt | LOW_JOINT | LOW_FLAT | 5228 | 0.003 | — |
| C2 | ALL | gt | HIGH_JOINT | FLAT | 5228 | -0.010 | — |
| C2 | ALL | gt | LEARN | FLAT | 5228 | -0.003 | — |
| C2 | ALL | gt | LEARN | HALF | 5228 | -0.005 | — |
| C2 | BOTH_NEW | teacher | LOW_JOINT | LOW_FLAT | 196 | 0.007 | — |
| C2 | BOTH_NEW | teacher | HIGH_JOINT | FLAT | 196 | -0.001 | — |
| C2 | BOTH_NEW | teacher | LEARN | FLAT | 196 | 0.004 | — |
| C2 | BOTH_NEW | teacher | LEARN | HALF | 196 | -0.000 | — |
| C2 | BOTH_NEW | gt | LOW_JOINT | LOW_FLAT | 196 | -0.000 | — |
| C2 | BOTH_NEW | gt | HIGH_JOINT | FLAT | 196 | -0.017 | — |
| C2 | BOTH_NEW | gt | LEARN | FLAT | 196 | -0.008 | — |
| C2 | BOTH_NEW | gt | LEARN | HALF | 196 | -0.005 | — |
| C2 | SUPPORTED | teacher | LOW_JOINT | LOW_FLAT | 5186 | 0.014 | — |
| C2 | SUPPORTED | teacher | HIGH_JOINT | FLAT | 5186 | 0.016 | — |
| C2 | SUPPORTED | teacher | LEARN | FLAT | 5186 | 0.017 | — |
| C2 | SUPPORTED | teacher | LEARN | HALF | 5186 | 0.002 | — |
| C2 | SUPPORTED | gt | LOW_JOINT | LOW_FLAT | 5186 | 0.004 | — |
| C2 | SUPPORTED | gt | HIGH_JOINT | FLAT | 5186 | -0.010 | — |
| C2 | SUPPORTED | gt | LEARN | FLAT | 5186 | -0.003 | — |
| C2 | SUPPORTED | gt | LEARN | HALF | 5186 | -0.005 | — |
| C3 | ALL | teacher | LOW_JOINT | LOW_FLAT | 908 | 0.020 | 0.00767, 0.02824 |
| C3 | ALL | teacher | HIGH_JOINT | FLAT | 908 | 0.021 | 0.00410, 0.03288 |
| C3 | ALL | teacher | LEARN | FLAT | 908 | 0.018 | 0.00687, 0.02697 |
| C3 | ALL | teacher | LEARN | HALF | 908 | 0.002 | -0.00006, 0.00436 |
| C3 | ALL | gt | LOW_JOINT | LOW_FLAT | 908 | 0.022 | 0.00891, 0.03210 |
| C3 | ALL | gt | HIGH_JOINT | FLAT | 908 | 0.030 | 0.00747, 0.04538 |
| C3 | ALL | gt | LEARN | FLAT | 908 | 0.024 | 0.00716, 0.03607 |
| C3 | ALL | gt | LEARN | HALF | 908 | 0.003 | -0.00115, 0.00657 |
| C3 | BOTH_NEW | teacher | LOW_JOINT | LOW_FLAT | 349 | 0.008 | 0.00564, 0.01038 |
| C3 | BOTH_NEW | teacher | HIGH_JOINT | FLAT | 349 | 0.008 | 0.00199, 0.01376 |
| C3 | BOTH_NEW | teacher | LEARN | FLAT | 349 | 0.005 | 0.00158, 0.01001 |
| C3 | BOTH_NEW | teacher | LEARN | HALF | 349 | -0.001 | -0.00292, 0.00050 |
| C3 | BOTH_NEW | gt | LOW_JOINT | LOW_FLAT | 349 | 0.009 | 0.00626, 0.01252 |
| C3 | BOTH_NEW | gt | HIGH_JOINT | FLAT | 349 | 0.011 | 0.00440, 0.01824 |
| C3 | BOTH_NEW | gt | LEARN | FLAT | 349 | 0.007 | 0.00299, 0.01205 |
| C3 | BOTH_NEW | gt | LEARN | HALF | 349 | -0.001 | -0.00278, 0.00074 |
| C3 | SUPPORTED | teacher | LOW_JOINT | LOW_FLAT | 723 | 0.025 | 0.01050, 0.03428 |
| C3 | SUPPORTED | teacher | HIGH_JOINT | FLAT | 723 | 0.026 | 0.00561, 0.04068 |
| C3 | SUPPORTED | teacher | LEARN | FLAT | 723 | 0.023 | 0.00919, 0.03323 |
| C3 | SUPPORTED | teacher | LEARN | HALF | 723 | 0.002 | -0.00007, 0.00561 |
| C3 | SUPPORTED | gt | LOW_JOINT | LOW_FLAT | 723 | 0.028 | 0.01261, 0.03815 |
| C3 | SUPPORTED | gt | HIGH_JOINT | FLAT | 723 | 0.037 | 0.01010, 0.05372 |
| C3 | SUPPORTED | gt | LEARN | FLAT | 723 | 0.030 | 0.00981, 0.04262 |
| C3 | SUPPORTED | gt | LEARN | HALF | 723 | 0.004 | -0.00155, 0.00789 |
| C4 | ALL | teacher | LOW_JOINT | LOW_FLAT | 908 | 0.007 | -0.00134, 0.01562 |
| C4 | ALL | teacher | HIGH_JOINT | FLAT | 908 | 0.007 | -0.00185, 0.01784 |
| C4 | ALL | teacher | LEARN | FLAT | 908 | 0.007 | 0.00129, 0.01408 |
| C4 | ALL | teacher | LEARN | HALF | 908 | -0.000 | -0.00116, 0.00160 |
| C4 | ALL | gt | LOW_JOINT | LOW_FLAT | 908 | 0.009 | -0.00146, 0.01869 |
| C4 | ALL | gt | HIGH_JOINT | FLAT | 908 | 0.008 | -0.00357, 0.02216 |
| C4 | ALL | gt | LEARN | FLAT | 908 | 0.007 | -0.00004, 0.01646 |
| C4 | ALL | gt | LEARN | HALF | 908 | -0.000 | -0.00131, 0.00159 |
| C4 | BOTH_NEW | teacher | LOW_JOINT | LOW_FLAT | 330 | 0.012 | 0.00521, 0.02034 |
| C4 | BOTH_NEW | teacher | HIGH_JOINT | FLAT | 330 | 0.017 | 0.00560, 0.02839 |
| C4 | BOTH_NEW | teacher | LEARN | FLAT | 330 | 0.010 | 0.00372, 0.01671 |
| C4 | BOTH_NEW | teacher | LEARN | HALF | 330 | -0.000 | -0.00247, 0.00147 |
| C4 | BOTH_NEW | gt | LOW_JOINT | LOW_FLAT | 330 | 0.010 | 0.00058, 0.02093 |
| C4 | BOTH_NEW | gt | HIGH_JOINT | FLAT | 330 | 0.011 | -0.00559, 0.02832 |
| C4 | BOTH_NEW | gt | LEARN | FLAT | 330 | 0.006 | -0.00322, 0.01647 |
| C4 | BOTH_NEW | gt | LEARN | HALF | 330 | -0.001 | -0.00339, 0.00119 |
| C4 | SUPPORTED | teacher | LOW_JOINT | LOW_FLAT | 695 | 0.009 | -0.00204, 0.02078 |
| C4 | SUPPORTED | teacher | HIGH_JOINT | FLAT | 695 | 0.008 | -0.00302, 0.02259 |
| C4 | SUPPORTED | teacher | LEARN | FLAT | 695 | 0.008 | 0.00129, 0.01745 |
| C4 | SUPPORTED | teacher | LEARN | HALF | 695 | -0.000 | -0.00181, 0.00205 |
| C4 | SUPPORTED | gt | LOW_JOINT | LOW_FLAT | 695 | 0.011 | -0.00264, 0.02355 |
| C4 | SUPPORTED | gt | HIGH_JOINT | FLAT | 695 | 0.009 | -0.00655, 0.02703 |
| C4 | SUPPORTED | gt | LEARN | FLAT | 695 | 0.008 | -0.00123, 0.02024 |
| C4 | SUPPORTED | gt | LEARN | HALF | 695 | -0.001 | -0.00176, 0.00197 |
| C5 | ALL | teacher | LOW_JOINT | LOW_FLAT | 5228 | 0.017 | — |
| C5 | ALL | teacher | HIGH_JOINT | FLAT | 5228 | 0.032 | — |
| C5 | ALL | teacher | LEARN | FLAT | 5228 | 0.031 | — |
| C5 | ALL | teacher | LEARN | HALF | 5228 | 0.009 | — |
| C5 | ALL | gt | LOW_JOINT | LOW_FLAT | 5228 | 0.002 | — |
| C5 | ALL | gt | HIGH_JOINT | FLAT | 5228 | -0.004 | — |
| C5 | ALL | gt | LEARN | FLAT | 5228 | -0.001 | — |
| C5 | ALL | gt | LEARN | HALF | 5228 | -0.006 | — |
| C5 | BOTH_NEW | teacher | LOW_JOINT | LOW_FLAT | 215 | 0.016 | — |
| C5 | BOTH_NEW | teacher | HIGH_JOINT | FLAT | 215 | 0.029 | — |
| C5 | BOTH_NEW | teacher | LEARN | FLAT | 215 | 0.028 | — |
| C5 | BOTH_NEW | teacher | LEARN | HALF | 215 | 0.007 | — |
| C5 | BOTH_NEW | gt | LOW_JOINT | LOW_FLAT | 215 | 0.004 | — |
| C5 | BOTH_NEW | gt | HIGH_JOINT | FLAT | 215 | 0.001 | — |
| C5 | BOTH_NEW | gt | LEARN | FLAT | 215 | 0.006 | — |
| C5 | BOTH_NEW | gt | LEARN | HALF | 215 | -0.002 | — |
| C5 | SUPPORTED | teacher | LOW_JOINT | LOW_FLAT | 5186 | 0.018 | — |
| C5 | SUPPORTED | teacher | HIGH_JOINT | FLAT | 5186 | 0.032 | — |
| C5 | SUPPORTED | teacher | LEARN | FLAT | 5186 | 0.032 | — |
| C5 | SUPPORTED | teacher | LEARN | HALF | 5186 | 0.009 | — |
| C5 | SUPPORTED | gt | LOW_JOINT | LOW_FLAT | 5186 | 0.002 | — |
| C5 | SUPPORTED | gt | HIGH_JOINT | FLAT | 5186 | -0.004 | — |
| C5 | SUPPORTED | gt | LEARN | FLAT | 5186 | -0.001 | — |
| C5 | SUPPORTED | gt | LEARN | HALF | 5186 | -0.006 | — |
| C6 | ALL | teacher | LOW_JOINT | LOW_FLAT | 883 | 0.001 | -0.00722, 0.01244 |
| C6 | ALL | teacher | HIGH_JOINT | FLAT | 883 | -0.004 | -0.01767, 0.01274 |
| C6 | ALL | teacher | LEARN | FLAT | 883 | 0.006 | -0.00091, 0.01494 |
| C6 | ALL | teacher | LEARN | HALF | 883 | 0.003 | 0.00051, 0.00566 |
| C6 | ALL | gt | LOW_JOINT | LOW_FLAT | 883 | -0.005 | -0.01430, 0.00532 |
| C6 | ALL | gt | HIGH_JOINT | FLAT | 883 | -0.014 | -0.02843, 0.00334 |
| C6 | ALL | gt | LEARN | FLAT | 883 | -0.002 | -0.01283, 0.00984 |
| C6 | ALL | gt | LEARN | HALF | 883 | 0.001 | -0.00427, 0.00490 |
| C6 | BOTH_NEW | teacher | LOW_JOINT | LOW_FLAT | 212 | 0.002 | -0.00635, 0.01059 |
| C6 | BOTH_NEW | teacher | HIGH_JOINT | FLAT | 212 | 0.002 | -0.01352, 0.01607 |
| C6 | BOTH_NEW | teacher | LEARN | FLAT | 212 | 0.004 | -0.00412, 0.01209 |
| C6 | BOTH_NEW | teacher | LEARN | HALF | 212 | 0.000 | -0.00171, 0.00237 |
| C6 | BOTH_NEW | gt | LOW_JOINT | LOW_FLAT | 212 | -0.003 | -0.01198, 0.00676 |
| C6 | BOTH_NEW | gt | HIGH_JOINT | FLAT | 212 | -0.006 | -0.02250, 0.00925 |
| C6 | BOTH_NEW | gt | LEARN | FLAT | 212 | 0.001 | -0.00726, 0.00976 |
| C6 | BOTH_NEW | gt | LEARN | HALF | 212 | 0.001 | -0.00027, 0.00322 |
| C6 | SUPPORTED | teacher | LOW_JOINT | LOW_FLAT | 777 | 0.001 | -0.00867, 0.01345 |
| C6 | SUPPORTED | teacher | HIGH_JOINT | FLAT | 777 | -0.005 | -0.02047, 0.01356 |
| C6 | SUPPORTED | teacher | LEARN | FLAT | 777 | 0.006 | -0.00143, 0.01666 |
| C6 | SUPPORTED | teacher | LEARN | HALF | 777 | 0.003 | 0.00059, 0.00652 |
| C6 | SUPPORTED | gt | LOW_JOINT | LOW_FLAT | 777 | -0.006 | -0.01589, 0.00667 |
| C6 | SUPPORTED | gt | HIGH_JOINT | FLAT | 777 | -0.016 | -0.03139, 0.00406 |
| C6 | SUPPORTED | gt | LEARN | FLAT | 777 | -0.002 | -0.01415, 0.01182 |
| C6 | SUPPORTED | gt | LEARN | HALF | 777 | 0.001 | -0.00488, 0.00571 |

[预登记](face_cross_binding_mass_protocol_20261201.md) · [数据及校验](face_cross_binding_mass_20261201.json)
