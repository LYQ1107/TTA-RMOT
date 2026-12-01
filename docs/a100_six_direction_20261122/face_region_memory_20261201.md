# 视觉塔的周边表征能否帮助另一人的指代判断

198 个探针帧、3,706 个列表，每列表一次固定抽样软答，问答由两种源权重共用。独立视觉重放使用 198 幅全景和 1904 个单人裁剪，分别为 46,368 和 190,400 个合并后的视觉 token。视觉塔 GPU 秒分别为 6.09 / 18.69。三个目标的挂钩/无挂钩完整模型比较另计 26 个样本前向。

| 方向 | 来源 | 范围 | 几何/读出 | 候选行 | GT Brier | 教师 Brier | 混合列表 | AUROC | R@1 |
|---|---|---|---|---|---|---|---|---|---|
| C1 | SAME | unasked | SOURCE | 5576 | 0.068 | 0.124 | 66 | 0.528 | 0.424 |
| C1 | SAME | unasked | FLAT | 5576 | 0.074 | 0.077 | 66 | 0.360 | 0.227 |
| C1 | SAME | unasked | RGB | 5576 | 0.074 | 0.076 | 66 | 0.423 | 0.258 |
| C1 | SAME | unasked | PERIPH | 5576 | 0.077 | 0.076 | 66 | 0.411 | 0.258 |
| C1 | SAME | unasked | CROP | 5576 | 0.075 | 0.076 | 66 | 0.406 | 0.273 |
| C1 | SAME | unasked | SHAM_PERIPH | 5576 | 0.078 | 0.079 | 66 | 0.353 | 0.242 |
| C1 | SAME | unasked | SHAM_CROP | 5576 | 0.076 | 0.079 | 66 | 0.352 | 0.197 |
| C1 | SAME | unasked | LEARN | 5576 | 0.074 | 0.076 | 66 | 0.419 | 0.273 |
| C1 | SAME | supported | SOURCE | 4335 | 0.068 | 0.129 | 47 | 0.521 | 0.362 |
| C1 | SAME | supported | FLAT | 4335 | 0.075 | 0.073 | 47 | 0.269 | 0.149 |
| C1 | SAME | supported | RGB | 4335 | 0.075 | 0.072 | 47 | 0.364 | 0.191 |
| C1 | SAME | supported | PERIPH | 4335 | 0.078 | 0.072 | 47 | 0.337 | 0.191 |
| C1 | SAME | supported | CROP | 4335 | 0.077 | 0.071 | 47 | 0.344 | 0.213 |
| C1 | SAME | supported | SHAM_PERIPH | 4335 | 0.080 | 0.076 | 47 | 0.268 | 0.149 |
| C1 | SAME | supported | SHAM_CROP | 4335 | 0.078 | 0.075 | 47 | 0.255 | 0.106 |
| C1 | SAME | supported | LEARN | 4335 | 0.076 | 0.071 | 47 | 0.351 | 0.213 |
| C1 | CROSS | unasked | SOURCE | 5576 | 0.068 | 0.124 | 66 | 0.528 | 0.424 |
| C1 | CROSS | unasked | FLAT | 5576 | 0.084 | 0.115 | 66 | 0.588 | 0.424 |
| C1 | CROSS | unasked | RGB | 5576 | 0.093 | 0.117 | 66 | 0.539 | 0.364 |
| C1 | CROSS | unasked | PERIPH | 5576 | 0.099 | 0.120 | 66 | 0.535 | 0.439 |
| C1 | CROSS | unasked | CROP | 5576 | 0.092 | 0.112 | 66 | 0.492 | 0.318 |
| C1 | CROSS | unasked | SHAM_PERIPH | 5576 | 0.099 | 0.119 | 66 | 0.579 | 0.424 |
| C1 | CROSS | unasked | SHAM_CROP | 5576 | 0.092 | 0.116 | 66 | 0.545 | 0.409 |
| C1 | CROSS | unasked | LEARN | 5576 | 0.091 | 0.114 | 66 | 0.529 | 0.379 |
| C1 | CROSS | supported | SOURCE | 5151 | 0.068 | 0.125 | 58 | 0.528 | 0.414 |
| C1 | CROSS | supported | FLAT | 5151 | 0.085 | 0.115 | 58 | 0.595 | 0.414 |
| C1 | CROSS | supported | RGB | 5151 | 0.095 | 0.117 | 58 | 0.540 | 0.345 |
| C1 | CROSS | supported | PERIPH | 5151 | 0.102 | 0.121 | 58 | 0.536 | 0.431 |
| C1 | CROSS | supported | CROP | 5151 | 0.094 | 0.112 | 58 | 0.487 | 0.293 |
| C1 | CROSS | supported | SHAM_PERIPH | 5151 | 0.101 | 0.120 | 58 | 0.585 | 0.414 |
| C1 | CROSS | supported | SHAM_CROP | 5151 | 0.094 | 0.116 | 58 | 0.547 | 0.397 |
| C1 | CROSS | supported | LEARN | 5151 | 0.093 | 0.114 | 58 | 0.529 | 0.362 |
| C2 | SAME | unasked | SOURCE | 7260 | 0.155 | 0.189 | 614 | 0.523 | 0.362 |
| C2 | SAME | unasked | FLAT | 7260 | 0.148 | 0.111 | 614 | 0.484 | 0.324 |
| C2 | SAME | unasked | RGB | 7260 | 0.150 | 0.113 | 614 | 0.507 | 0.336 |
| C2 | SAME | unasked | PERIPH | 7260 | 0.149 | 0.112 | 614 | 0.500 | 0.322 |
| C2 | SAME | unasked | CROP | 7260 | 0.150 | 0.112 | 614 | 0.499 | 0.329 |
| C2 | SAME | unasked | SHAM_PERIPH | 7260 | 0.149 | 0.113 | 614 | 0.493 | 0.334 |
| C2 | SAME | unasked | SHAM_CROP | 7260 | 0.150 | 0.113 | 614 | 0.483 | 0.314 |
| C2 | SAME | unasked | LEARN | 7260 | 0.148 | 0.111 | 614 | 0.510 | 0.336 |
| C2 | SAME | supported | SOURCE | 5446 | 0.156 | 0.190 | 464 | 0.506 | 0.336 |
| C2 | SAME | supported | FLAT | 5446 | 0.152 | 0.100 | 464 | 0.470 | 0.304 |
| C2 | SAME | supported | RGB | 5446 | 0.155 | 0.103 | 464 | 0.501 | 0.319 |
| C2 | SAME | supported | PERIPH | 5446 | 0.154 | 0.103 | 464 | 0.491 | 0.302 |
| C2 | SAME | supported | CROP | 5446 | 0.156 | 0.102 | 464 | 0.491 | 0.310 |
| C2 | SAME | supported | SHAM_PERIPH | 5446 | 0.154 | 0.104 | 464 | 0.482 | 0.315 |
| C2 | SAME | supported | SHAM_CROP | 5446 | 0.155 | 0.104 | 464 | 0.469 | 0.291 |
| C2 | SAME | supported | LEARN | 5446 | 0.153 | 0.101 | 464 | 0.505 | 0.319 |
| C2 | CROSS | unasked | SOURCE | 7260 | 0.155 | 0.189 | 614 | 0.523 | 0.362 |
| C2 | CROSS | unasked | FLAT | 7260 | 0.162 | 0.126 | 614 | 0.534 | 0.362 |
| C2 | CROSS | unasked | RGB | 7260 | 0.166 | 0.129 | 614 | 0.538 | 0.345 |
| C2 | CROSS | unasked | PERIPH | 7260 | 0.169 | 0.127 | 614 | 0.492 | 0.314 |
| C2 | CROSS | unasked | CROP | 7260 | 0.168 | 0.125 | 614 | 0.504 | 0.321 |
| C2 | CROSS | unasked | SHAM_PERIPH | 7260 | 0.167 | 0.128 | 614 | 0.524 | 0.360 |
| C2 | CROSS | unasked | SHAM_CROP | 7260 | 0.168 | 0.125 | 614 | 0.499 | 0.337 |
| C2 | CROSS | unasked | LEARN | 7260 | 0.163 | 0.124 | 614 | 0.508 | 0.342 |
| C2 | CROSS | supported | SOURCE | 6420 | 0.158 | 0.193 | 532 | 0.519 | 0.350 |
| C2 | CROSS | supported | FLAT | 6420 | 0.166 | 0.121 | 532 | 0.532 | 0.350 |
| C2 | CROSS | supported | RGB | 6420 | 0.170 | 0.124 | 532 | 0.537 | 0.331 |
| C2 | CROSS | supported | PERIPH | 6420 | 0.174 | 0.122 | 532 | 0.483 | 0.295 |
| C2 | CROSS | supported | CROP | 6420 | 0.173 | 0.120 | 532 | 0.497 | 0.303 |
| C2 | CROSS | supported | SHAM_PERIPH | 6420 | 0.171 | 0.123 | 532 | 0.521 | 0.348 |
| C2 | CROSS | supported | SHAM_CROP | 6420 | 0.172 | 0.121 | 532 | 0.492 | 0.321 |
| C2 | CROSS | supported | LEARN | 6420 | 0.168 | 0.119 | 532 | 0.502 | 0.327 |
| C3 | SAME | unasked | SOURCE | 12364 | 0.279 | 0.307 | 865 | 0.701 | 0.669 |
| C3 | SAME | unasked | FLAT | 12364 | 0.215 | 0.181 | 865 | 0.650 | 0.614 |
| C3 | SAME | unasked | RGB | 12364 | 0.207 | 0.174 | 865 | 0.678 | 0.671 |
| C3 | SAME | unasked | PERIPH | 12364 | 0.212 | 0.177 | 865 | 0.665 | 0.642 |
| C3 | SAME | unasked | CROP | 12364 | 0.211 | 0.173 | 865 | 0.676 | 0.649 |
| C3 | SAME | unasked | SHAM_PERIPH | 12364 | 0.216 | 0.182 | 865 | 0.644 | 0.618 |
| C3 | SAME | unasked | SHAM_CROP | 12364 | 0.218 | 0.181 | 865 | 0.635 | 0.632 |
| C3 | SAME | unasked | LEARN | 12364 | 0.207 | 0.173 | 865 | 0.678 | 0.666 |
| C3 | SAME | supported | SOURCE | 9068 | 0.278 | 0.311 | 647 | 0.693 | 0.662 |
| C3 | SAME | supported | FLAT | 9068 | 0.202 | 0.158 | 647 | 0.632 | 0.590 |
| C3 | SAME | supported | RGB | 9068 | 0.191 | 0.149 | 647 | 0.670 | 0.662 |
| C3 | SAME | supported | PERIPH | 9068 | 0.197 | 0.153 | 647 | 0.654 | 0.629 |
| C3 | SAME | supported | CROP | 9068 | 0.196 | 0.147 | 647 | 0.667 | 0.635 |
| C3 | SAME | supported | SHAM_PERIPH | 9068 | 0.204 | 0.159 | 647 | 0.623 | 0.595 |
| C3 | SAME | supported | SHAM_CROP | 9068 | 0.206 | 0.158 | 647 | 0.612 | 0.612 |
| C3 | SAME | supported | LEARN | 9068 | 0.190 | 0.148 | 647 | 0.670 | 0.660 |
| C3 | CROSS | unasked | SOURCE | 12364 | 0.279 | 0.307 | 865 | 0.701 | 0.669 |
| C3 | CROSS | unasked | FLAT | 12364 | 0.244 | 0.206 | 865 | 0.642 | 0.638 |
| C3 | CROSS | unasked | RGB | 12364 | 0.239 | 0.201 | 865 | 0.641 | 0.627 |
| C3 | CROSS | unasked | PERIPH | 12364 | 0.238 | 0.196 | 865 | 0.653 | 0.624 |
| C3 | CROSS | unasked | CROP | 12364 | 0.238 | 0.191 | 865 | 0.651 | 0.627 |
| C3 | CROSS | unasked | SHAM_PERIPH | 12364 | 0.240 | 0.198 | 865 | 0.651 | 0.630 |
| C3 | CROSS | unasked | SHAM_CROP | 12364 | 0.241 | 0.196 | 865 | 0.642 | 0.617 |
| C3 | CROSS | unasked | LEARN | 12364 | 0.235 | 0.194 | 865 | 0.652 | 0.624 |
| C3 | CROSS | supported | SOURCE | 10896 | 0.278 | 0.310 | 765 | 0.700 | 0.660 |
| C3 | CROSS | supported | FLAT | 10896 | 0.238 | 0.195 | 765 | 0.634 | 0.625 |
| C3 | CROSS | supported | RGB | 10896 | 0.232 | 0.189 | 765 | 0.632 | 0.612 |
| C3 | CROSS | supported | PERIPH | 10896 | 0.231 | 0.183 | 765 | 0.646 | 0.609 |
| C3 | CROSS | supported | CROP | 10896 | 0.231 | 0.178 | 765 | 0.643 | 0.612 |
| C3 | CROSS | supported | SHAM_PERIPH | 10896 | 0.234 | 0.186 | 765 | 0.644 | 0.616 |
| C3 | CROSS | supported | SHAM_CROP | 10896 | 0.234 | 0.184 | 765 | 0.634 | 0.601 |
| C3 | CROSS | supported | LEARN | 10896 | 0.228 | 0.182 | 765 | 0.645 | 0.609 |
| C4 | SAME | unasked | SOURCE | 12364 | 0.478 | 0.530 | 865 | 0.603 | 0.554 |
| C4 | SAME | unasked | FLAT | 12364 | 0.255 | 0.211 | 865 | 0.519 | 0.423 |
| C4 | SAME | unasked | RGB | 12364 | 0.242 | 0.201 | 865 | 0.584 | 0.513 |
| C4 | SAME | unasked | PERIPH | 12364 | 0.250 | 0.205 | 865 | 0.567 | 0.480 |
| C4 | SAME | unasked | CROP | 12364 | 0.248 | 0.202 | 865 | 0.579 | 0.509 |
| C4 | SAME | unasked | SHAM_PERIPH | 12364 | 0.258 | 0.213 | 865 | 0.522 | 0.440 |
| C4 | SAME | unasked | SHAM_CROP | 12364 | 0.258 | 0.212 | 865 | 0.519 | 0.451 |
| C4 | SAME | unasked | LEARN | 12364 | 0.243 | 0.200 | 865 | 0.590 | 0.512 |
| C4 | SAME | supported | SOURCE | 9068 | 0.480 | 0.539 | 647 | 0.593 | 0.535 |
| C4 | SAME | supported | FLAT | 9068 | 0.214 | 0.155 | 647 | 0.496 | 0.386 |
| C4 | SAME | supported | RGB | 9068 | 0.197 | 0.141 | 647 | 0.584 | 0.505 |
| C4 | SAME | supported | PERIPH | 9068 | 0.208 | 0.148 | 647 | 0.560 | 0.461 |
| C4 | SAME | supported | CROP | 9068 | 0.205 | 0.143 | 647 | 0.576 | 0.502 |
| C4 | SAME | supported | SHAM_PERIPH | 9068 | 0.218 | 0.159 | 647 | 0.499 | 0.408 |
| C4 | SAME | supported | SHAM_CROP | 9068 | 0.218 | 0.157 | 647 | 0.495 | 0.419 |
| C4 | SAME | supported | LEARN | 9068 | 0.198 | 0.141 | 647 | 0.592 | 0.505 |
| C4 | CROSS | unasked | SOURCE | 12364 | 0.478 | 0.530 | 865 | 0.603 | 0.554 |
| C4 | CROSS | unasked | FLAT | 12364 | 0.299 | 0.218 | 865 | 0.571 | 0.563 |
| C4 | CROSS | unasked | RGB | 12364 | 0.298 | 0.222 | 865 | 0.522 | 0.475 |
| C4 | CROSS | unasked | PERIPH | 12364 | 0.300 | 0.221 | 865 | 0.519 | 0.487 |
| C4 | CROSS | unasked | CROP | 12364 | 0.300 | 0.218 | 865 | 0.543 | 0.506 |
| C4 | CROSS | unasked | SHAM_PERIPH | 12364 | 0.299 | 0.220 | 865 | 0.544 | 0.502 |
| C4 | CROSS | unasked | SHAM_CROP | 12364 | 0.298 | 0.217 | 865 | 0.543 | 0.502 |
| C4 | CROSS | unasked | LEARN | 12364 | 0.295 | 0.217 | 865 | 0.522 | 0.467 |
| C4 | CROSS | supported | SOURCE | 10896 | 0.477 | 0.534 | 765 | 0.599 | 0.541 |
| C4 | CROSS | supported | FLAT | 10896 | 0.273 | 0.180 | 765 | 0.563 | 0.552 |
| C4 | CROSS | supported | RGB | 10896 | 0.273 | 0.184 | 765 | 0.507 | 0.452 |
| C4 | CROSS | supported | PERIPH | 10896 | 0.275 | 0.183 | 765 | 0.504 | 0.465 |
| C4 | CROSS | supported | CROP | 10896 | 0.274 | 0.180 | 765 | 0.531 | 0.488 |
| C4 | CROSS | supported | SHAM_PERIPH | 10896 | 0.273 | 0.181 | 765 | 0.532 | 0.482 |
| C4 | CROSS | supported | SHAM_CROP | 10896 | 0.272 | 0.179 | 765 | 0.531 | 0.482 |
| C4 | CROSS | supported | LEARN | 10896 | 0.269 | 0.179 | 765 | 0.508 | 0.443 |
| C5 | SAME | unasked | SOURCE | 7260 | 0.173 | 0.190 | 614 | 0.670 | 0.541 |
| C5 | SAME | unasked | FLAT | 7260 | 0.170 | 0.131 | 614 | 0.671 | 0.550 |
| C5 | SAME | unasked | RGB | 7260 | 0.171 | 0.132 | 614 | 0.675 | 0.552 |
| C5 | SAME | unasked | PERIPH | 7260 | 0.171 | 0.131 | 614 | 0.653 | 0.526 |
| C5 | SAME | unasked | CROP | 7260 | 0.172 | 0.132 | 614 | 0.647 | 0.533 |
| C5 | SAME | unasked | SHAM_PERIPH | 7260 | 0.172 | 0.133 | 614 | 0.654 | 0.536 |
| C5 | SAME | unasked | SHAM_CROP | 7260 | 0.172 | 0.133 | 614 | 0.639 | 0.521 |
| C5 | SAME | unasked | LEARN | 7260 | 0.170 | 0.130 | 614 | 0.663 | 0.537 |
| C5 | SAME | supported | SOURCE | 5446 | 0.180 | 0.193 | 464 | 0.666 | 0.532 |
| C5 | SAME | supported | FLAT | 5446 | 0.178 | 0.126 | 464 | 0.658 | 0.534 |
| C5 | SAME | supported | RGB | 5446 | 0.179 | 0.126 | 464 | 0.664 | 0.539 |
| C5 | SAME | supported | PERIPH | 5446 | 0.179 | 0.125 | 464 | 0.635 | 0.504 |
| C5 | SAME | supported | CROP | 5446 | 0.180 | 0.126 | 464 | 0.627 | 0.513 |
| C5 | SAME | supported | SHAM_PERIPH | 5446 | 0.180 | 0.127 | 464 | 0.636 | 0.517 |
| C5 | SAME | supported | SHAM_CROP | 5446 | 0.181 | 0.128 | 464 | 0.616 | 0.498 |
| C5 | SAME | supported | LEARN | 5446 | 0.177 | 0.124 | 464 | 0.649 | 0.519 |
| C5 | CROSS | unasked | SOURCE | 7260 | 0.173 | 0.190 | 614 | 0.670 | 0.541 |
| C5 | CROSS | unasked | FLAT | 7260 | 0.187 | 0.158 | 614 | 0.677 | 0.539 |
| C5 | CROSS | unasked | RGB | 7260 | 0.191 | 0.155 | 614 | 0.641 | 0.536 |
| C5 | CROSS | unasked | PERIPH | 7260 | 0.189 | 0.152 | 614 | 0.640 | 0.513 |
| C5 | CROSS | unasked | CROP | 7260 | 0.190 | 0.151 | 614 | 0.643 | 0.498 |
| C5 | CROSS | unasked | SHAM_PERIPH | 7260 | 0.191 | 0.155 | 614 | 0.627 | 0.477 |
| C5 | CROSS | unasked | SHAM_CROP | 7260 | 0.191 | 0.152 | 614 | 0.630 | 0.502 |
| C5 | CROSS | unasked | LEARN | 7260 | 0.187 | 0.150 | 614 | 0.637 | 0.511 |
| C5 | CROSS | supported | SOURCE | 6420 | 0.179 | 0.193 | 532 | 0.651 | 0.515 |
| C5 | CROSS | supported | FLAT | 6420 | 0.195 | 0.156 | 532 | 0.659 | 0.513 |
| C5 | CROSS | supported | RGB | 6420 | 0.199 | 0.153 | 532 | 0.618 | 0.509 |
| C5 | CROSS | supported | PERIPH | 6420 | 0.197 | 0.150 | 532 | 0.617 | 0.483 |
| C5 | CROSS | supported | CROP | 6420 | 0.198 | 0.149 | 532 | 0.620 | 0.466 |
| C5 | CROSS | supported | SHAM_PERIPH | 6420 | 0.199 | 0.153 | 532 | 0.602 | 0.442 |
| C5 | CROSS | supported | SHAM_CROP | 6420 | 0.199 | 0.149 | 532 | 0.605 | 0.470 |
| C5 | CROSS | supported | LEARN | 6420 | 0.195 | 0.147 | 532 | 0.614 | 0.481 |
| C6 | SAME | unasked | SOURCE | 5576 | 0.165 | 0.173 | 66 | 0.703 | 0.561 |
| C6 | SAME | unasked | FLAT | 5576 | 0.122 | 0.110 | 66 | 0.606 | 0.485 |
| C6 | SAME | unasked | RGB | 5576 | 0.116 | 0.105 | 66 | 0.627 | 0.515 |
| C6 | SAME | unasked | PERIPH | 5576 | 0.122 | 0.108 | 66 | 0.631 | 0.485 |
| C6 | SAME | unasked | CROP | 5576 | 0.121 | 0.108 | 66 | 0.609 | 0.439 |
| C6 | SAME | unasked | SHAM_PERIPH | 5576 | 0.122 | 0.110 | 66 | 0.585 | 0.455 |
| C6 | SAME | unasked | SHAM_CROP | 5576 | 0.123 | 0.110 | 66 | 0.595 | 0.470 |
| C6 | SAME | unasked | LEARN | 5576 | 0.117 | 0.105 | 66 | 0.623 | 0.515 |
| C6 | SAME | supported | SOURCE | 4335 | 0.169 | 0.176 | 47 | 0.707 | 0.532 |
| C6 | SAME | supported | FLAT | 4335 | 0.116 | 0.100 | 47 | 0.591 | 0.468 |
| C6 | SAME | supported | RGB | 4335 | 0.108 | 0.094 | 47 | 0.617 | 0.511 |
| C6 | SAME | supported | PERIPH | 4335 | 0.116 | 0.098 | 47 | 0.629 | 0.468 |
| C6 | SAME | supported | CROP | 4335 | 0.115 | 0.098 | 47 | 0.595 | 0.404 |
| C6 | SAME | supported | SHAM_PERIPH | 4335 | 0.117 | 0.100 | 47 | 0.556 | 0.404 |
| C6 | SAME | supported | SHAM_CROP | 4335 | 0.117 | 0.101 | 47 | 0.579 | 0.447 |
| C6 | SAME | supported | LEARN | 4335 | 0.110 | 0.094 | 47 | 0.618 | 0.511 |
| C6 | CROSS | unasked | SOURCE | 5576 | 0.165 | 0.173 | 66 | 0.703 | 0.561 |
| C6 | CROSS | unasked | FLAT | 5576 | 0.147 | 0.147 | 66 | 0.643 | 0.515 |
| C6 | CROSS | unasked | RGB | 5576 | 0.147 | 0.143 | 66 | 0.623 | 0.485 |
| C6 | CROSS | unasked | PERIPH | 5576 | 0.151 | 0.145 | 66 | 0.669 | 0.591 |
| C6 | CROSS | unasked | CROP | 5576 | 0.152 | 0.145 | 66 | 0.634 | 0.470 |
| C6 | CROSS | unasked | SHAM_PERIPH | 5576 | 0.153 | 0.147 | 66 | 0.646 | 0.530 |
| C6 | CROSS | unasked | SHAM_CROP | 5576 | 0.154 | 0.150 | 66 | 0.665 | 0.515 |
| C6 | CROSS | unasked | LEARN | 5576 | 0.147 | 0.142 | 66 | 0.662 | 0.561 |
| C6 | CROSS | supported | SOURCE | 5151 | 0.164 | 0.172 | 58 | 0.704 | 0.552 |
| C6 | CROSS | supported | FLAT | 5151 | 0.145 | 0.145 | 58 | 0.636 | 0.500 |
| C6 | CROSS | supported | RGB | 5151 | 0.146 | 0.140 | 58 | 0.613 | 0.466 |
| C6 | CROSS | supported | PERIPH | 5151 | 0.150 | 0.142 | 58 | 0.666 | 0.586 |
| C6 | CROSS | supported | CROP | 5151 | 0.151 | 0.142 | 58 | 0.626 | 0.448 |
| C6 | CROSS | supported | SHAM_PERIPH | 5151 | 0.152 | 0.144 | 58 | 0.639 | 0.517 |
| C6 | CROSS | supported | SHAM_CROP | 5151 | 0.154 | 0.147 | 58 | 0.662 | 0.500 |
| C6 | CROSS | supported | LEARN | 5151 | 0.146 | 0.139 | 58 | 0.658 | 0.552 |

| 方向 | 来源 | 范围 | 策略 | 对照 | 候选 | GT Brier 改善 | 2.5% | 97.5% |
|---|---|---|---|---|---|---|---|---|
| C1 | SAME | unasked | PERIPH | RGB | 5576 | -0.003 | -0.005 | -0.001 |
| C1 | SAME | unasked | PERIPH | SHAM_PERIPH | 5576 | 0.001 | 0.000 | 0.002 |
| C1 | SAME | unasked | CROP | PERIPH | 5576 | 0.001 | -0.001 | 0.002 |
| C1 | SAME | unasked | CROP | SHAM_CROP | 5576 | 0.001 | 0.000 | 0.002 |
| C1 | SAME | unasked | LEARN | RGB | 5576 | -0.000 | -0.002 | 0.001 |
| C1 | SAME | unasked | PERIPH | FLAT | 5576 | -0.003 | -0.004 | -0.001 |
| C1 | SAME | supported | PERIPH | RGB | 4335 | -0.003 | -0.007 | -0.001 |
| C1 | SAME | supported | PERIPH | SHAM_PERIPH | 4335 | 0.001 | 0.000 | 0.002 |
| C1 | SAME | supported | CROP | PERIPH | 4335 | 0.001 | -0.001 | 0.003 |
| C1 | SAME | supported | CROP | SHAM_CROP | 4335 | 0.001 | 0.000 | 0.003 |
| C1 | SAME | supported | LEARN | RGB | 4335 | -0.001 | -0.002 | 0.001 |
| C1 | SAME | supported | PERIPH | FLAT | 4335 | -0.004 | -0.006 | -0.002 |
| C1 | CROSS | unasked | PERIPH | RGB | 5576 | -0.006 | -0.020 | 0.006 |
| C1 | CROSS | unasked | PERIPH | SHAM_PERIPH | 5576 | -0.001 | -0.003 | 0.002 |
| C1 | CROSS | unasked | CROP | PERIPH | 5576 | 0.008 | -0.003 | 0.016 |
| C1 | CROSS | unasked | CROP | SHAM_CROP | 5576 | 0.000 | -0.004 | 0.003 |
| C1 | CROSS | unasked | LEARN | RGB | 5576 | 0.002 | -0.004 | 0.008 |
| C1 | CROSS | unasked | PERIPH | FLAT | 5576 | -0.016 | -0.025 | -0.007 |
| C1 | CROSS | supported | PERIPH | RGB | 5151 | -0.007 | -0.022 | 0.007 |
| C1 | CROSS | supported | PERIPH | SHAM_PERIPH | 5151 | -0.001 | -0.004 | 0.002 |
| C1 | CROSS | supported | CROP | PERIPH | 5151 | 0.008 | -0.003 | 0.017 |
| C1 | CROSS | supported | CROP | SHAM_CROP | 5151 | 0.000 | -0.004 | 0.003 |
| C1 | CROSS | supported | LEARN | RGB | 5151 | 0.002 | -0.004 | 0.009 |
| C1 | CROSS | supported | PERIPH | FLAT | 5151 | -0.017 | -0.027 | -0.007 |
| C2 | SAME | unasked | PERIPH | RGB | 7260 | 0.000 | — | — |
| C2 | SAME | unasked | PERIPH | SHAM_PERIPH | 7260 | 0.000 | — | — |
| C2 | SAME | unasked | CROP | PERIPH | 7260 | -0.001 | — | — |
| C2 | SAME | unasked | CROP | SHAM_CROP | 7260 | -0.000 | — | — |
| C2 | SAME | unasked | LEARN | RGB | 7260 | 0.001 | — | — |
| C2 | SAME | unasked | PERIPH | FLAT | 7260 | -0.002 | — | — |
| C2 | SAME | supported | PERIPH | RGB | 5446 | 0.000 | — | — |
| C2 | SAME | supported | PERIPH | SHAM_PERIPH | 5446 | 0.000 | — | — |
| C2 | SAME | supported | CROP | PERIPH | 5446 | -0.001 | — | — |
| C2 | SAME | supported | CROP | SHAM_CROP | 5446 | -0.000 | — | — |
| C2 | SAME | supported | LEARN | RGB | 5446 | 0.002 | — | — |
| C2 | SAME | supported | PERIPH | FLAT | 5446 | -0.002 | — | — |
| C2 | CROSS | unasked | PERIPH | RGB | 7260 | -0.003 | — | — |
| C2 | CROSS | unasked | PERIPH | SHAM_PERIPH | 7260 | -0.002 | — | — |
| C2 | CROSS | unasked | CROP | PERIPH | 7260 | 0.000 | — | — |
| C2 | CROSS | unasked | CROP | SHAM_CROP | 7260 | -0.001 | — | — |
| C2 | CROSS | unasked | LEARN | RGB | 7260 | 0.002 | — | — |
| C2 | CROSS | unasked | PERIPH | FLAT | 7260 | -0.006 | — | — |
| C2 | CROSS | supported | PERIPH | RGB | 6420 | -0.003 | — | — |
| C2 | CROSS | supported | PERIPH | SHAM_PERIPH | 6420 | -0.002 | — | — |
| C2 | CROSS | supported | CROP | PERIPH | 6420 | 0.000 | — | — |
| C2 | CROSS | supported | CROP | SHAM_CROP | 6420 | -0.001 | — | — |
| C2 | CROSS | supported | LEARN | RGB | 6420 | 0.003 | — | — |
| C2 | CROSS | supported | PERIPH | FLAT | 6420 | -0.007 | — | — |
| C3 | SAME | unasked | PERIPH | RGB | 12364 | -0.004 | -0.013 | 0.002 |
| C3 | SAME | unasked | PERIPH | SHAM_PERIPH | 12364 | 0.005 | 0.003 | 0.008 |
| C3 | SAME | unasked | CROP | PERIPH | 12364 | 0.001 | -0.003 | 0.006 |
| C3 | SAME | unasked | CROP | SHAM_CROP | 12364 | 0.007 | 0.004 | 0.013 |
| C3 | SAME | unasked | LEARN | RGB | 12364 | 0.001 | -0.002 | 0.002 |
| C3 | SAME | unasked | PERIPH | FLAT | 12364 | 0.003 | 0.002 | 0.005 |
| C3 | SAME | supported | PERIPH | RGB | 9068 | -0.006 | -0.018 | 0.002 |
| C3 | SAME | supported | PERIPH | SHAM_PERIPH | 9068 | 0.006 | 0.004 | 0.011 |
| C3 | SAME | supported | CROP | PERIPH | 9068 | 0.001 | -0.004 | 0.008 |
| C3 | SAME | supported | CROP | SHAM_CROP | 9068 | 0.010 | 0.005 | 0.018 |
| C3 | SAME | supported | LEARN | RGB | 9068 | 0.001 | -0.002 | 0.003 |
| C3 | SAME | supported | PERIPH | FLAT | 9068 | 0.005 | 0.002 | 0.007 |
| C3 | CROSS | unasked | PERIPH | RGB | 12364 | 0.001 | -0.001 | 0.004 |
| C3 | CROSS | unasked | PERIPH | SHAM_PERIPH | 12364 | 0.003 | -0.001 | 0.006 |
| C3 | CROSS | unasked | CROP | PERIPH | 12364 | -0.000 | -0.002 | 0.002 |
| C3 | CROSS | unasked | CROP | SHAM_CROP | 12364 | 0.003 | -0.001 | 0.007 |
| C3 | CROSS | unasked | LEARN | RGB | 12364 | 0.004 | 0.002 | 0.005 |
| C3 | CROSS | unasked | PERIPH | FLAT | 12364 | 0.007 | 0.001 | 0.014 |
| C3 | CROSS | supported | PERIPH | RGB | 10896 | 0.001 | -0.001 | 0.004 |
| C3 | CROSS | supported | PERIPH | SHAM_PERIPH | 10896 | 0.003 | -0.001 | 0.007 |
| C3 | CROSS | supported | CROP | PERIPH | 10896 | -0.000 | -0.002 | 0.002 |
| C3 | CROSS | supported | CROP | SHAM_CROP | 10896 | 0.003 | -0.001 | 0.008 |
| C3 | CROSS | supported | LEARN | RGB | 10896 | 0.004 | 0.002 | 0.006 |
| C3 | CROSS | supported | PERIPH | FLAT | 10896 | 0.007 | 0.001 | 0.016 |
| C4 | SAME | unasked | PERIPH | RGB | 12364 | -0.008 | -0.017 | -0.001 |
| C4 | SAME | unasked | PERIPH | SHAM_PERIPH | 12364 | 0.008 | 0.005 | 0.011 |
| C4 | SAME | unasked | CROP | PERIPH | 12364 | 0.002 | -0.002 | 0.006 |
| C4 | SAME | unasked | CROP | SHAM_CROP | 12364 | 0.009 | 0.005 | 0.015 |
| C4 | SAME | unasked | LEARN | RGB | 12364 | -0.001 | -0.003 | 0.001 |
| C4 | SAME | unasked | PERIPH | FLAT | 12364 | 0.005 | 0.003 | 0.007 |
| C4 | SAME | supported | PERIPH | RGB | 9068 | -0.010 | -0.023 | -0.001 |
| C4 | SAME | supported | PERIPH | SHAM_PERIPH | 9068 | 0.010 | 0.007 | 0.015 |
| C4 | SAME | supported | CROP | PERIPH | 9068 | 0.002 | -0.002 | 0.008 |
| C4 | SAME | supported | CROP | SHAM_CROP | 9068 | 0.013 | 0.007 | 0.020 |
| C4 | SAME | supported | LEARN | RGB | 9068 | -0.001 | -0.004 | 0.002 |
| C4 | SAME | supported | PERIPH | FLAT | 9068 | 0.006 | 0.004 | 0.009 |
| C4 | CROSS | unasked | PERIPH | RGB | 12364 | -0.002 | -0.006 | 0.002 |
| C4 | CROSS | unasked | PERIPH | SHAM_PERIPH | 12364 | -0.002 | -0.004 | 0.000 |
| C4 | CROSS | unasked | CROP | PERIPH | 12364 | 0.001 | -0.003 | 0.003 |
| C4 | CROSS | unasked | CROP | SHAM_CROP | 12364 | -0.002 | -0.005 | 0.000 |
| C4 | CROSS | unasked | LEARN | RGB | 12364 | 0.003 | 0.001 | 0.005 |
| C4 | CROSS | unasked | PERIPH | FLAT | 12364 | -0.001 | -0.009 | 0.006 |
| C4 | CROSS | supported | PERIPH | RGB | 10896 | -0.003 | -0.007 | 0.002 |
| C4 | CROSS | supported | PERIPH | SHAM_PERIPH | 10896 | -0.002 | -0.004 | 0.000 |
| C4 | CROSS | supported | CROP | PERIPH | 10896 | 0.001 | -0.003 | 0.003 |
| C4 | CROSS | supported | CROP | SHAM_CROP | 10896 | -0.002 | -0.005 | 0.000 |
| C4 | CROSS | supported | LEARN | RGB | 10896 | 0.003 | 0.001 | 0.006 |
| C4 | CROSS | supported | PERIPH | FLAT | 10896 | -0.002 | -0.010 | 0.007 |
| C5 | SAME | unasked | PERIPH | RGB | 7260 | 0.000 | — | — |
| C5 | SAME | unasked | PERIPH | SHAM_PERIPH | 7260 | 0.001 | — | — |
| C5 | SAME | unasked | CROP | PERIPH | 7260 | -0.001 | — | — |
| C5 | SAME | unasked | CROP | SHAM_CROP | 7260 | 0.000 | — | — |
| C5 | SAME | unasked | LEARN | RGB | 7260 | 0.001 | — | — |
| C5 | SAME | unasked | PERIPH | FLAT | 7260 | -0.001 | — | — |
| C5 | SAME | supported | PERIPH | RGB | 5446 | 0.000 | — | — |
| C5 | SAME | supported | PERIPH | SHAM_PERIPH | 5446 | 0.001 | — | — |
| C5 | SAME | supported | CROP | PERIPH | 5446 | -0.001 | — | — |
| C5 | SAME | supported | CROP | SHAM_CROP | 5446 | 0.000 | — | — |
| C5 | SAME | supported | LEARN | RGB | 5446 | 0.002 | — | — |
| C5 | SAME | supported | PERIPH | FLAT | 5446 | -0.001 | — | — |
| C5 | CROSS | unasked | PERIPH | RGB | 7260 | 0.002 | — | — |
| C5 | CROSS | unasked | PERIPH | SHAM_PERIPH | 7260 | 0.001 | — | — |
| C5 | CROSS | unasked | CROP | PERIPH | 7260 | -0.000 | — | — |
| C5 | CROSS | unasked | CROP | SHAM_CROP | 7260 | 0.001 | — | — |
| C5 | CROSS | unasked | LEARN | RGB | 7260 | 0.004 | — | — |
| C5 | CROSS | unasked | PERIPH | FLAT | 7260 | -0.002 | — | — |
| C5 | CROSS | supported | PERIPH | RGB | 6420 | 0.002 | — | — |
| C5 | CROSS | supported | PERIPH | SHAM_PERIPH | 6420 | 0.001 | — | — |
| C5 | CROSS | supported | CROP | PERIPH | 6420 | -0.000 | — | — |
| C5 | CROSS | supported | CROP | SHAM_CROP | 6420 | 0.001 | — | — |
| C5 | CROSS | supported | LEARN | RGB | 6420 | 0.005 | — | — |
| C5 | CROSS | supported | PERIPH | FLAT | 6420 | -0.002 | — | — |
| C6 | SAME | unasked | PERIPH | RGB | 5576 | -0.006 | -0.012 | 0.002 |
| C6 | SAME | unasked | PERIPH | SHAM_PERIPH | 5576 | 0.001 | -0.000 | 0.002 |
| C6 | SAME | unasked | CROP | PERIPH | 5576 | 0.001 | -0.001 | 0.002 |
| C6 | SAME | unasked | CROP | SHAM_CROP | 5576 | 0.001 | 0.000 | 0.003 |
| C6 | SAME | unasked | LEARN | RGB | 5576 | -0.001 | -0.004 | 0.002 |
| C6 | SAME | unasked | PERIPH | FLAT | 5576 | -0.000 | -0.003 | 0.003 |
| C6 | SAME | supported | PERIPH | RGB | 4335 | -0.007 | -0.015 | 0.002 |
| C6 | SAME | supported | PERIPH | SHAM_PERIPH | 4335 | 0.001 | -0.000 | 0.002 |
| C6 | SAME | supported | CROP | PERIPH | 4335 | 0.001 | -0.001 | 0.003 |
| C6 | SAME | supported | CROP | SHAM_CROP | 4335 | 0.002 | 0.000 | 0.005 |
| C6 | SAME | supported | LEARN | RGB | 4335 | -0.002 | -0.005 | 0.002 |
| C6 | SAME | supported | PERIPH | FLAT | 4335 | -0.000 | -0.003 | 0.004 |
| C6 | CROSS | unasked | PERIPH | RGB | 5576 | -0.004 | -0.009 | 0.003 |
| C6 | CROSS | unasked | PERIPH | SHAM_PERIPH | 5576 | 0.002 | -0.001 | 0.003 |
| C6 | CROSS | unasked | CROP | PERIPH | 5576 | -0.001 | -0.010 | 0.010 |
| C6 | CROSS | unasked | CROP | SHAM_CROP | 5576 | 0.002 | -0.004 | 0.005 |
| C6 | CROSS | unasked | LEARN | RGB | 5576 | 0.000 | -0.001 | 0.004 |
| C6 | CROSS | unasked | PERIPH | FLAT | 5576 | -0.005 | -0.016 | 0.008 |
| C6 | CROSS | supported | PERIPH | RGB | 5151 | -0.004 | -0.009 | 0.003 |
| C6 | CROSS | supported | PERIPH | SHAM_PERIPH | 5151 | 0.002 | -0.001 | 0.003 |
| C6 | CROSS | supported | CROP | PERIPH | 5151 | -0.001 | -0.011 | 0.011 |
| C6 | CROSS | supported | CROP | SHAM_CROP | 5151 | 0.002 | -0.004 | 0.005 |
| C6 | CROSS | supported | LEARN | RGB | 5151 | 0.000 | -0.002 | 0.004 |
| C6 | CROSS | supported | PERIPH | FLAT | 5151 | -0.005 | -0.018 | 0.009 |

支持子集要求该合法范围内至少两个其它历史样本，未抽中的候选决定主评价；同一帧全部预报在任何本帧回答揭示前完成。按原视频聚类；KITTI 只报告点估计。图像编码时间不含原付费教师的历史成本；探针调用时钟与在线跟踪时钟不同。

[预登记](face_region_memory_protocol_20261201.md) · [机器结果](face_region_memory_20261201.json)
