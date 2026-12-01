# 向不同表达、不同身份同时传递已有视觉证据

先预测后揭示。本句和本人的以往观察都排除出检索集。SUPPORTED 要求其它至少两句及两人，BOTH_NEW 要求本句和本人以前都从未被提问。

| 方向 | 切片 | 评价 | 问数 | SOURCE | JOINT | TEXT | VISUAL | FLAT | SHAM_ID | SHAM_TEXT | HALF | LEARN |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C1 | ALL | teacher | 883 | 0.399 | 0.377 | 0.383 | 0.377 | 0.381 | 0.373 | 0.384 | 0.378 | 0.370 |
| C1 | ALL | gt | 883 | 0.315 | 0.333 | 0.361 | 0.344 | 0.362 | 0.335 | 0.327 | 0.314 | 0.312 |
| C1 | BOTH_NEW | teacher | 168 | 0.330 | 0.318 | 0.310 | 0.321 | 0.312 | 0.318 | 0.323 | 0.319 | 0.318 |
| C1 | BOTH_NEW | gt | 168 | 0.296 | 0.311 | 0.316 | 0.325 | 0.321 | 0.307 | 0.310 | 0.299 | 0.299 |
| C1 | SUPPORTED | teacher | 701 | 0.385 | 0.354 | 0.361 | 0.353 | 0.357 | 0.350 | 0.363 | 0.357 | 0.347 |
| C1 | SUPPORTED | gt | 701 | 0.264 | 0.283 | 0.318 | 0.297 | 0.318 | 0.286 | 0.277 | 0.262 | 0.261 |
| C2 | ALL | teacher | 5228 | 0.299 | 0.227 | 0.168 | 0.194 | 0.186 | 0.230 | 0.229 | 0.258 | 0.227 |
| C2 | ALL | gt | 5228 | 0.238 | 0.223 | 0.240 | 0.238 | 0.240 | 0.224 | 0.223 | 0.226 | 0.222 |
| C2 | BOTH_NEW | teacher | 196 | 0.233 | 0.177 | 0.143 | 0.156 | 0.153 | 0.178 | 0.188 | 0.200 | 0.176 |
| C2 | BOTH_NEW | gt | 196 | 0.188 | 0.188 | 0.227 | 0.211 | 0.219 | 0.193 | 0.189 | 0.183 | 0.187 |
| C2 | SUPPORTED | teacher | 5186 | 0.299 | 0.226 | 0.167 | 0.193 | 0.185 | 0.229 | 0.229 | 0.258 | 0.226 |
| C2 | SUPPORTED | gt | 5186 | 0.236 | 0.221 | 0.239 | 0.237 | 0.239 | 0.223 | 0.221 | 0.224 | 0.221 |
| C3 | ALL | teacher | 908 | 0.416 | 0.343 | 0.312 | 0.327 | 0.316 | 0.345 | 0.352 | 0.374 | 0.356 |
| C3 | ALL | gt | 908 | 0.480 | 0.409 | 0.379 | 0.399 | 0.392 | 0.412 | 0.421 | 0.439 | 0.423 |
| C3 | BOTH_NEW | teacher | 349 | 0.365 | 0.326 | 0.308 | 0.305 | 0.299 | 0.324 | 0.320 | 0.343 | 0.339 |
| C3 | BOTH_NEW | gt | 349 | 0.434 | 0.396 | 0.381 | 0.379 | 0.377 | 0.396 | 0.392 | 0.412 | 0.410 |
| C3 | SUPPORTED | teacher | 723 | 0.449 | 0.357 | 0.318 | 0.338 | 0.324 | 0.360 | 0.369 | 0.396 | 0.374 |
| C3 | SUPPORTED | gt | 723 | 0.507 | 0.418 | 0.380 | 0.404 | 0.395 | 0.421 | 0.433 | 0.456 | 0.435 |
| C4 | ALL | teacher | 908 | 0.615 | 0.383 | 0.321 | 0.294 | 0.276 | 0.386 | 0.400 | 0.479 | 0.405 |
| C4 | ALL | gt | 908 | 0.642 | 0.425 | 0.372 | 0.354 | 0.343 | 0.429 | 0.451 | 0.513 | 0.447 |
| C4 | BOTH_NEW | teacher | 330 | 0.601 | 0.458 | 0.420 | 0.391 | 0.383 | 0.462 | 0.459 | 0.519 | 0.488 |
| C4 | BOTH_NEW | gt | 330 | 0.620 | 0.495 | 0.463 | 0.439 | 0.433 | 0.496 | 0.499 | 0.547 | 0.525 |
| C4 | SUPPORTED | teacher | 695 | 0.634 | 0.343 | 0.264 | 0.235 | 0.213 | 0.346 | 0.363 | 0.463 | 0.366 |
| C4 | SUPPORTED | gt | 695 | 0.658 | 0.387 | 0.320 | 0.303 | 0.289 | 0.392 | 0.418 | 0.497 | 0.411 |
| C5 | ALL | teacher | 5228 | 0.290 | 0.254 | 0.225 | 0.253 | 0.255 | 0.257 | 0.261 | 0.270 | 0.254 |
| C5 | ALL | gt | 5228 | 0.275 | 0.274 | 0.284 | 0.286 | 0.286 | 0.276 | 0.279 | 0.272 | 0.274 |
| C5 | BOTH_NEW | teacher | 215 | 0.262 | 0.225 | 0.203 | 0.229 | 0.228 | 0.238 | 0.238 | 0.241 | 0.225 |
| C5 | BOTH_NEW | gt | 215 | 0.219 | 0.221 | 0.235 | 0.238 | 0.243 | 0.228 | 0.225 | 0.217 | 0.221 |
| C5 | SUPPORTED | teacher | 5186 | 0.290 | 0.253 | 0.224 | 0.253 | 0.255 | 0.257 | 0.260 | 0.269 | 0.253 |
| C5 | SUPPORTED | gt | 5186 | 0.274 | 0.273 | 0.283 | 0.286 | 0.286 | 0.275 | 0.278 | 0.271 | 0.273 |
| C6 | ALL | teacher | 883 | 0.350 | 0.314 | 0.311 | 0.303 | 0.303 | 0.320 | 0.316 | 0.326 | 0.317 |
| C6 | ALL | gt | 883 | 0.340 | 0.312 | 0.310 | 0.300 | 0.296 | 0.315 | 0.307 | 0.320 | 0.312 |
| C6 | BOTH_NEW | teacher | 212 | 0.292 | 0.280 | 0.279 | 0.281 | 0.281 | 0.285 | 0.282 | 0.283 | 0.281 |
| C6 | BOTH_NEW | gt | 212 | 0.291 | 0.288 | 0.283 | 0.290 | 0.284 | 0.293 | 0.286 | 0.287 | 0.284 |
| C6 | SUPPORTED | teacher | 777 | 0.348 | 0.308 | 0.305 | 0.296 | 0.295 | 0.315 | 0.310 | 0.321 | 0.311 |
| C6 | SUPPORTED | gt | 777 | 0.335 | 0.303 | 0.301 | 0.289 | 0.285 | 0.307 | 0.297 | 0.312 | 0.303 |

| 方向 | 切片 | 评价 | 方法 | 比较 | 问数 | Brier改善 | 视频聚类区间 |
|---|---|---|---|---|---|---|---|
| C1 | ALL | teacher | JOINT | SOURCE | 883 | 0.022 | -0.00412, 0.04872 |
| C1 | ALL | teacher | JOINT | SHAM_ID | 883 | -0.003 | -0.00616, -0.00055 |
| C1 | ALL | teacher | JOINT | SHAM_TEXT | 883 | 0.007 | 0.00056, 0.01544 |
| C1 | ALL | teacher | LEARN | HALF | 883 | 0.008 | 0.00366, 0.01310 |
| C1 | ALL | gt | JOINT | SOURCE | 883 | -0.018 | -0.03435, 0.00155 |
| C1 | ALL | gt | JOINT | SHAM_ID | 883 | 0.002 | -0.00296, 0.00690 |
| C1 | ALL | gt | JOINT | SHAM_TEXT | 883 | -0.005 | -0.01044, 0.00003 |
| C1 | ALL | gt | LEARN | HALF | 883 | 0.002 | -0.00342, 0.00730 |
| C1 | BOTH_NEW | teacher | JOINT | SOURCE | 168 | 0.012 | -0.00293, 0.02847 |
| C1 | BOTH_NEW | teacher | JOINT | SHAM_ID | 168 | 0.000 | -0.00396, 0.00395 |
| C1 | BOTH_NEW | teacher | JOINT | SHAM_TEXT | 168 | 0.005 | -0.00091, 0.01161 |
| C1 | BOTH_NEW | teacher | LEARN | HALF | 168 | 0.000 | -0.00120, 0.00193 |
| C1 | BOTH_NEW | gt | JOINT | SOURCE | 168 | -0.015 | -0.02865, 0.00045 |
| C1 | BOTH_NEW | gt | JOINT | SHAM_ID | 168 | -0.004 | -0.00903, 0.00062 |
| C1 | BOTH_NEW | gt | JOINT | SHAM_TEXT | 168 | -0.002 | -0.00651, 0.00359 |
| C1 | BOTH_NEW | gt | LEARN | HALF | 168 | -0.001 | -0.00184, 0.00071 |
| C1 | SUPPORTED | teacher | JOINT | SOURCE | 701 | 0.031 | -0.00114, 0.06444 |
| C1 | SUPPORTED | teacher | JOINT | SHAM_ID | 701 | -0.004 | -0.00771, -0.00055 |
| C1 | SUPPORTED | teacher | JOINT | SHAM_TEXT | 701 | 0.009 | 0.00099, 0.01992 |
| C1 | SUPPORTED | teacher | LEARN | HALF | 701 | 0.010 | 0.00444, 0.01636 |
| C1 | SUPPORTED | gt | JOINT | SOURCE | 701 | -0.019 | -0.03987, 0.00624 |
| C1 | SUPPORTED | gt | JOINT | SHAM_ID | 701 | 0.003 | -0.00363, 0.00882 |
| C1 | SUPPORTED | gt | JOINT | SHAM_TEXT | 701 | -0.006 | -0.01258, 0.00051 |
| C1 | SUPPORTED | gt | LEARN | HALF | 701 | 0.002 | -0.00485, 0.00892 |
| C2 | ALL | teacher | JOINT | SOURCE | 5228 | 0.072 | — |
| C2 | ALL | teacher | JOINT | SHAM_ID | 5228 | 0.003 | — |
| C2 | ALL | teacher | JOINT | SHAM_TEXT | 5228 | 0.003 | — |
| C2 | ALL | teacher | LEARN | HALF | 5228 | 0.031 | — |
| C2 | ALL | gt | JOINT | SOURCE | 5228 | 0.015 | — |
| C2 | ALL | gt | JOINT | SHAM_ID | 5228 | 0.002 | — |
| C2 | ALL | gt | JOINT | SHAM_TEXT | 5228 | -0.000 | — |
| C2 | ALL | gt | LEARN | HALF | 5228 | 0.003 | — |
| C2 | BOTH_NEW | teacher | JOINT | SOURCE | 196 | 0.056 | — |
| C2 | BOTH_NEW | teacher | JOINT | SHAM_ID | 196 | 0.001 | — |
| C2 | BOTH_NEW | teacher | JOINT | SHAM_TEXT | 196 | 0.012 | — |
| C2 | BOTH_NEW | teacher | LEARN | HALF | 196 | 0.024 | — |
| C2 | BOTH_NEW | gt | JOINT | SOURCE | 196 | -0.000 | — |
| C2 | BOTH_NEW | gt | JOINT | SHAM_ID | 196 | 0.005 | — |
| C2 | BOTH_NEW | gt | JOINT | SHAM_TEXT | 196 | 0.001 | — |
| C2 | BOTH_NEW | gt | LEARN | HALF | 196 | -0.004 | — |
| C2 | SUPPORTED | teacher | JOINT | SOURCE | 5186 | 0.073 | — |
| C2 | SUPPORTED | teacher | JOINT | SHAM_ID | 5186 | 0.003 | — |
| C2 | SUPPORTED | teacher | JOINT | SHAM_TEXT | 5186 | 0.002 | — |
| C2 | SUPPORTED | teacher | LEARN | HALF | 5186 | 0.031 | — |
| C2 | SUPPORTED | gt | JOINT | SOURCE | 5186 | 0.015 | — |
| C2 | SUPPORTED | gt | JOINT | SHAM_ID | 5186 | 0.002 | — |
| C2 | SUPPORTED | gt | JOINT | SHAM_TEXT | 5186 | -0.000 | — |
| C2 | SUPPORTED | gt | LEARN | HALF | 5186 | 0.003 | — |
| C3 | ALL | teacher | JOINT | SOURCE | 908 | 0.073 | 0.05062, 0.09082 |
| C3 | ALL | teacher | JOINT | SHAM_ID | 908 | 0.002 | -0.00322, 0.00670 |
| C3 | ALL | teacher | JOINT | SHAM_TEXT | 908 | 0.010 | -0.00132, 0.01975 |
| C3 | ALL | teacher | LEARN | HALF | 908 | 0.018 | 0.00985, 0.02437 |
| C3 | ALL | gt | JOINT | SOURCE | 908 | 0.071 | 0.04763, 0.08808 |
| C3 | ALL | gt | JOINT | SHAM_ID | 908 | 0.003 | -0.00267, 0.00823 |
| C3 | ALL | gt | JOINT | SHAM_TEXT | 908 | 0.012 | -0.00028, 0.02043 |
| C3 | ALL | gt | LEARN | HALF | 908 | 0.016 | 0.00617, 0.02439 |
| C3 | BOTH_NEW | teacher | JOINT | SOURCE | 349 | 0.039 | 0.02524, 0.05621 |
| C3 | BOTH_NEW | teacher | JOINT | SHAM_ID | 349 | -0.002 | -0.00681, 0.00251 |
| C3 | BOTH_NEW | teacher | JOINT | SHAM_TEXT | 349 | -0.006 | -0.01429, 0.00079 |
| C3 | BOTH_NEW | teacher | LEARN | HALF | 349 | 0.004 | 0.00058, 0.00766 |
| C3 | BOTH_NEW | gt | JOINT | SOURCE | 349 | 0.038 | 0.02321, 0.05406 |
| C3 | BOTH_NEW | gt | JOINT | SHAM_ID | 349 | -0.000 | -0.00569, 0.00384 |
| C3 | BOTH_NEW | gt | JOINT | SHAM_TEXT | 349 | -0.005 | -0.01427, 0.00340 |
| C3 | BOTH_NEW | gt | LEARN | HALF | 349 | 0.003 | -0.00071, 0.00672 |
| C3 | SUPPORTED | teacher | JOINT | SOURCE | 723 | 0.092 | 0.06422, 0.12251 |
| C3 | SUPPORTED | teacher | JOINT | SHAM_ID | 723 | 0.003 | -0.00412, 0.00853 |
| C3 | SUPPORTED | teacher | JOINT | SHAM_TEXT | 723 | 0.012 | -0.00184, 0.02416 |
| C3 | SUPPORTED | teacher | LEARN | HALF | 723 | 0.023 | 0.01228, 0.03065 |
| C3 | SUPPORTED | gt | JOINT | SOURCE | 723 | 0.089 | 0.06055, 0.11236 |
| C3 | SUPPORTED | gt | JOINT | SHAM_ID | 723 | 0.004 | -0.00353, 0.01014 |
| C3 | SUPPORTED | gt | JOINT | SHAM_TEXT | 723 | 0.015 | -0.00052, 0.02453 |
| C3 | SUPPORTED | gt | LEARN | HALF | 723 | 0.020 | 0.00813, 0.02949 |
| C4 | ALL | teacher | JOINT | SOURCE | 908 | 0.232 | 0.18528, 0.29153 |
| C4 | ALL | teacher | JOINT | SHAM_ID | 908 | 0.003 | -0.00203, 0.00939 |
| C4 | ALL | teacher | JOINT | SHAM_TEXT | 908 | 0.017 | -0.00189, 0.03253 |
| C4 | ALL | teacher | LEARN | HALF | 908 | 0.074 | 0.05489, 0.09584 |
| C4 | ALL | gt | JOINT | SOURCE | 908 | 0.217 | 0.17410, 0.26186 |
| C4 | ALL | gt | JOINT | SHAM_ID | 908 | 0.004 | -0.00371, 0.01396 |
| C4 | ALL | gt | JOINT | SHAM_TEXT | 908 | 0.026 | 0.00918, 0.03804 |
| C4 | ALL | gt | LEARN | HALF | 908 | 0.066 | 0.04620, 0.08357 |
| C4 | BOTH_NEW | teacher | JOINT | SOURCE | 330 | 0.142 | 0.10927, 0.18063 |
| C4 | BOTH_NEW | teacher | JOINT | SHAM_ID | 330 | 0.003 | -0.00368, 0.01217 |
| C4 | BOTH_NEW | teacher | JOINT | SHAM_TEXT | 330 | 0.001 | -0.01945, 0.01883 |
| C4 | BOTH_NEW | teacher | LEARN | HALF | 330 | 0.031 | 0.02192, 0.04209 |
| C4 | BOTH_NEW | gt | JOINT | SOURCE | 330 | 0.125 | 0.09530, 0.15758 |
| C4 | BOTH_NEW | gt | JOINT | SHAM_ID | 330 | 0.001 | -0.00765, 0.01151 |
| C4 | BOTH_NEW | gt | JOINT | SHAM_TEXT | 330 | 0.004 | -0.01409, 0.01873 |
| C4 | BOTH_NEW | gt | LEARN | HALF | 330 | 0.022 | 0.01302, 0.03245 |
| C4 | SUPPORTED | teacher | JOINT | SOURCE | 695 | 0.290 | 0.22972, 0.37641 |
| C4 | SUPPORTED | teacher | JOINT | SHAM_ID | 695 | 0.003 | -0.00306, 0.01194 |
| C4 | SUPPORTED | teacher | JOINT | SHAM_TEXT | 695 | 0.020 | -0.00715, 0.03910 |
| C4 | SUPPORTED | teacher | LEARN | HALF | 695 | 0.097 | 0.07344, 0.12724 |
| C4 | SUPPORTED | gt | JOINT | SOURCE | 695 | 0.271 | 0.22540, 0.33333 |
| C4 | SUPPORTED | gt | JOINT | SHAM_ID | 695 | 0.005 | -0.00507, 0.01797 |
| C4 | SUPPORTED | gt | JOINT | SHAM_TEXT | 695 | 0.031 | 0.00759, 0.04543 |
| C4 | SUPPORTED | gt | LEARN | HALF | 695 | 0.086 | 0.06380, 0.10842 |
| C5 | ALL | teacher | JOINT | SOURCE | 5228 | 0.036 | — |
| C5 | ALL | teacher | JOINT | SHAM_ID | 5228 | 0.003 | — |
| C5 | ALL | teacher | JOINT | SHAM_TEXT | 5228 | 0.007 | — |
| C5 | ALL | teacher | LEARN | HALF | 5228 | 0.015 | — |
| C5 | ALL | gt | JOINT | SOURCE | 5228 | 0.001 | — |
| C5 | ALL | gt | JOINT | SHAM_ID | 5228 | 0.002 | — |
| C5 | ALL | gt | JOINT | SHAM_TEXT | 5228 | 0.005 | — |
| C5 | ALL | gt | LEARN | HALF | 5228 | -0.002 | — |
| C5 | BOTH_NEW | teacher | JOINT | SOURCE | 215 | 0.037 | — |
| C5 | BOTH_NEW | teacher | JOINT | SHAM_ID | 215 | 0.013 | — |
| C5 | BOTH_NEW | teacher | JOINT | SHAM_TEXT | 215 | 0.013 | — |
| C5 | BOTH_NEW | teacher | LEARN | HALF | 215 | 0.015 | — |
| C5 | BOTH_NEW | gt | JOINT | SOURCE | 215 | -0.002 | — |
| C5 | BOTH_NEW | gt | JOINT | SHAM_ID | 215 | 0.007 | — |
| C5 | BOTH_NEW | gt | JOINT | SHAM_TEXT | 215 | 0.004 | — |
| C5 | BOTH_NEW | gt | LEARN | HALF | 215 | -0.004 | — |
| C5 | SUPPORTED | teacher | JOINT | SOURCE | 5186 | 0.036 | — |
| C5 | SUPPORTED | teacher | JOINT | SHAM_ID | 5186 | 0.003 | — |
| C5 | SUPPORTED | teacher | JOINT | SHAM_TEXT | 5186 | 0.007 | — |
| C5 | SUPPORTED | teacher | LEARN | HALF | 5186 | 0.015 | — |
| C5 | SUPPORTED | gt | JOINT | SOURCE | 5186 | 0.001 | — |
| C5 | SUPPORTED | gt | JOINT | SHAM_ID | 5186 | 0.002 | — |
| C5 | SUPPORTED | gt | JOINT | SHAM_TEXT | 5186 | 0.005 | — |
| C5 | SUPPORTED | gt | LEARN | HALF | 5186 | -0.002 | — |
| C6 | ALL | teacher | JOINT | SOURCE | 883 | 0.036 | 0.01404, 0.05785 |
| C6 | ALL | teacher | JOINT | SHAM_ID | 883 | 0.007 | 0.00066, 0.01234 |
| C6 | ALL | teacher | JOINT | SHAM_TEXT | 883 | 0.002 | -0.00489, 0.00919 |
| C6 | ALL | teacher | LEARN | HALF | 883 | 0.009 | 0.00268, 0.01598 |
| C6 | ALL | gt | JOINT | SOURCE | 883 | 0.027 | -0.00626, 0.05952 |
| C6 | ALL | gt | JOINT | SHAM_ID | 883 | 0.003 | -0.00174, 0.00757 |
| C6 | ALL | gt | JOINT | SHAM_TEXT | 883 | -0.005 | -0.01140, 0.00013 |
| C6 | ALL | gt | LEARN | HALF | 883 | 0.008 | -0.00228, 0.01859 |
| C6 | BOTH_NEW | teacher | JOINT | SOURCE | 212 | 0.012 | -0.00421, 0.02933 |
| C6 | BOTH_NEW | teacher | JOINT | SHAM_ID | 212 | 0.004 | -0.00337, 0.01244 |
| C6 | BOTH_NEW | teacher | JOINT | SHAM_TEXT | 212 | 0.001 | -0.00294, 0.00568 |
| C6 | BOTH_NEW | teacher | LEARN | HALF | 212 | 0.003 | -0.00044, 0.00650 |
| C6 | BOTH_NEW | gt | JOINT | SOURCE | 212 | 0.004 | -0.01569, 0.02233 |
| C6 | BOTH_NEW | gt | JOINT | SHAM_ID | 212 | 0.005 | -0.00225, 0.01283 |
| C6 | BOTH_NEW | gt | JOINT | SHAM_TEXT | 212 | -0.002 | -0.00543, 0.00134 |
| C6 | BOTH_NEW | gt | LEARN | HALF | 212 | 0.003 | -0.00051, 0.00626 |
| C6 | SUPPORTED | teacher | JOINT | SOURCE | 777 | 0.040 | 0.01548, 0.06378 |
| C6 | SUPPORTED | teacher | JOINT | SHAM_ID | 777 | 0.007 | 0.00048, 0.01355 |
| C6 | SUPPORTED | teacher | JOINT | SHAM_TEXT | 777 | 0.002 | -0.00556, 0.01068 |
| C6 | SUPPORTED | teacher | LEARN | HALF | 777 | 0.010 | 0.00309, 0.01783 |
| C6 | SUPPORTED | gt | JOINT | SOURCE | 777 | 0.032 | -0.00677, 0.06666 |
| C6 | SUPPORTED | gt | JOINT | SHAM_ID | 777 | 0.004 | -0.00185, 0.00888 |
| C6 | SUPPORTED | gt | JOINT | SHAM_TEXT | 777 | -0.006 | -0.01319, 0.00009 |
| C6 | SUPPORTED | gt | LEARN | HALF | 777 | 0.009 | -0.00263, 0.02082 |

一次付费观察的关联性诊断，全部是开发域。每方向按真实样本数聚合。原题流已固定，所测 Brier 差不能等同整套政策的 HOTA。

[运行前规则](face_cross_binding_protocol_20261201.md) · [机器结果](face_cross_binding_20261201.json)
