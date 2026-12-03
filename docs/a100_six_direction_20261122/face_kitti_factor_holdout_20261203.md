# KITTI 留整组成分排序的完整官评

晋级 {'C2': False, 'C5': False}。两方向各 4 个完整 KITTI DEV 视频，各 862 条表达。原框、ID、人数与已付费保护位均不变。生成 GT 打开为 0，因果前缀逐位一致。新增 GPU 与教师调用为 0。正式评测在密封后独立执行，复算误差 0.0。

| 方向 | 配置 | HOTA | DetA | DetRe | AssA | IDF1 | TP50 | FP50 | 行数 |
|---|---|---|---|---|---|---|---|---|---|
| C2 | BASE | 33.856 | 21.548 | 38.568 | 53.309 | 35.323 | 205284 | 381678 | 586962 |
| C2 | POOL | 30.940 | 18.269 | 30.762 | 52.509 | 31.092 | 164225 | 331269 | 495494 |
| C2 | NOW__MAIN_AT_POOL | 29.670 | 17.509 | 29.682 | 50.373 | 29.821 | 158487 | 337007 | 495494 |
| C2 | NOW__POOL_AT_MAIN | 32.835 | 20.638 | 37.225 | 52.359 | 34.062 | 198136 | 388826 | 586962 |
| C2 | NOW__MAIN_AT_MAIN | 32.423 | 20.356 | 36.807 | 51.761 | 33.581 | 195841 | 391121 | 586962 |
| C2 | ALIAS__MAIN_AT_POOL | 29.734 | 17.571 | 29.772 | 50.412 | 29.910 | 158961 | 336533 | 495494 |
| C2 | ALIAS__POOL_AT_MAIN | 32.881 | 20.682 | 37.291 | 52.391 | 34.124 | 198473 | 388489 | 586962 |
| C2 | ALIAS__MAIN_AT_MAIN | 32.522 | 20.454 | 36.954 | 51.829 | 33.715 | 196633 | 390329 | 586962 |
| C2 | FACTOR__MAIN_AT_POOL | 29.781 | 17.631 | 29.857 | 50.401 | 29.987 | 159405 | 336089 | 495494 |
| C2 | FACTOR__POOL_AT_MAIN | 32.899 | 20.705 | 37.325 | 52.390 | 34.153 | 198645 | 388317 | 586962 |
| C2 | FACTOR__MAIN_AT_MAIN | 32.630 | 20.546 | 37.092 | 51.937 | 33.849 | 197345 | 389617 | 586962 |
| C2 | SHAM__MAIN_AT_POOL | 29.955 | 17.821 | 30.126 | 50.453 | 30.293 | 160859 | 334635 | 495494 |
| C2 | SHAM__POOL_AT_MAIN | 32.810 | 20.681 | 37.286 | 52.172 | 34.111 | 198529 | 388433 | 586962 |
| C2 | SHAM__MAIN_AT_MAIN | 32.887 | 20.825 | 37.504 | 52.054 | 34.247 | 199586 | 387376 | 586962 |
| C2 | ADAPT__MAIN_AT_POOL | 29.812 | 17.667 | 29.908 | 50.404 | 30.037 | 159682 | 335812 | 495494 |
| C2 | ADAPT__POOL_AT_MAIN | 32.892 | 20.704 | 37.323 | 52.371 | 34.150 | 198627 | 388335 | 586962 |
| C2 | ADAPT__MAIN_AT_MAIN | 32.661 | 20.576 | 37.136 | 51.961 | 33.888 | 197577 | 389385 | 586962 |
| C5 | BASE | 34.141 | 22.458 | 41.517 | 52.052 | 36.406 | 221404 | 410098 | 631502 |
| C5 | POOL | 33.617 | 20.839 | 36.112 | 54.362 | 34.249 | 192376 | 354317 | 546693 |
| C5 | NOW__MAIN_AT_POOL | 32.524 | 20.046 | 34.977 | 52.901 | 33.083 | 186361 | 360332 | 546693 |
| C5 | NOW__POOL_AT_MAIN | 33.700 | 22.031 | 40.876 | 51.695 | 35.834 | 217925 | 413577 | 631502 |
| C5 | NOW__MAIN_AT_MAIN | 33.317 | 21.758 | 40.464 | 51.165 | 35.413 | 215816 | 415686 | 631502 |
| C5 | ALIAS__MAIN_AT_POOL | 32.603 | 20.117 | 35.080 | 52.972 | 33.186 | 186908 | 359785 | 546693 |
| C5 | ALIAS__POOL_AT_MAIN | 33.716 | 22.055 | 40.912 | 51.689 | 35.866 | 218112 | 413390 | 631502 |
| C5 | ALIAS__MAIN_AT_MAIN | 33.409 | 21.837 | 40.583 | 51.265 | 35.529 | 216446 | 415056 | 631502 |
| C5 | FACTOR__MAIN_AT_POOL | 32.649 | 20.174 | 35.162 | 52.970 | 33.271 | 187355 | 359338 | 546693 |
| C5 | FACTOR__POOL_AT_MAIN | 33.751 | 22.087 | 40.960 | 51.721 | 35.910 | 218343 | 413159 | 631502 |
| C5 | FACTOR__MAIN_AT_MAIN | 33.488 | 21.927 | 40.719 | 51.292 | 35.660 | 217180 | 414322 | 631502 |
| C5 | SHAM__MAIN_AT_POOL | 32.652 | 20.189 | 35.183 | 52.938 | 33.312 | 187435 | 359258 | 546693 |
| C5 | SHAM__POOL_AT_MAIN | 33.580 | 21.960 | 40.766 | 51.498 | 35.743 | 217357 | 414145 | 631502 |
| C5 | SHAM__MAIN_AT_MAIN | 33.570 | 22.008 | 40.840 | 51.357 | 35.774 | 217817 | 413685 | 631502 |
| C5 | ADAPT__MAIN_AT_POOL | 32.666 | 20.196 | 35.193 | 52.969 | 33.299 | 187526 | 359167 | 546693 |
| C5 | ADAPT__POOL_AT_MAIN | 33.744 | 22.076 | 40.943 | 51.725 | 35.893 | 218248 | 413254 | 631502 |
| C5 | ADAPT__MAIN_AT_MAIN | 33.519 | 21.958 | 40.765 | 51.315 | 35.700 | 217428 | 414074 | 631502 |

| 方向 | 排序 | 同 pooled 人数相对 NOW | 相对 ALIAS | 相对 SHAM | 相对 pooled | 同主方法人数相对 pooled |
|---|---|---|---|---|---|---|
| C2 | NOW | 0.000 | -0.064 | -0.286 | -1.271 | -0.413 |
| C2 | ALIAS | 0.064 | 0.000 | -0.222 | -1.207 | -0.359 |
| C2 | FACTOR | 0.111 | 0.047 | -0.175 | -1.160 | -0.269 |
| C2 | SHAM | 0.286 | 0.222 | 0.000 | -0.985 | 0.077 |
| C2 | ADAPT | 0.142 | 0.078 | -0.144 | -1.129 | -0.231 |
| C5 | NOW | 0.000 | -0.079 | -0.128 | -1.093 | -0.383 |
| C5 | ALIAS | 0.079 | 0.000 | -0.049 | -1.014 | -0.307 |
| C5 | FACTOR | 0.125 | 0.046 | -0.003 | -0.968 | -0.263 |
| C5 | SHAM | 0.128 | 0.049 | 0.000 | -0.965 | -0.010 |
| C5 | ADAPT | 0.142 | 0.063 | 0.014 | -0.951 | -0.225 |

| 方向 | 配置 | 较正式名单增真 | 减真 | 增假 | 减假 |
|---|---|---|---|---|---|
| C2 | ALIAS | 48587 | 94780 | 193149 | 238424 |
| C2 | FACTOR | 48471 | 94215 | 191618 | 237342 |
| C2 | SHAM | 48313 | 92625 | 187032 | 234188 |
| C2 | ADAPT | 48482 | 93951 | 191212 | 237211 |
| C5 | ALIAS | 48404 | 82504 | 190663 | 241372 |
| C5 | FACTOR | 48276 | 81927 | 189179 | 240337 |
| C5 | SHAM | 47657 | 81256 | 187917 | 239127 |
| C5 | ADAPT | 48313 | 81797 | 188725 | 240050 |

| 单元 | 供体 | 可用表达 | 候选评分数 | 教师核验 | NOW Brier | FACTOR Brier | ADAPT Brier | 原调用 | 原 token |
|---|---|---|---|---|---|---|---|---|---|
| native/C2/0005 | MAIN | 61 | 63379 | 149 | 0.256 | 0.190 | 0.207 | 473 | 120142 |
| native/C2/0005 | POOL | 61 | 63379 | 110 | 0.189 | 0.173 | 0.174 | 473 | 120142 |
| native/C2/0011 | MAIN | 73 | 182573 | 271 | 0.277 | 0.199 | 0.208 | 975 | 234098 |
| native/C2/0011 | POOL | 73 | 182573 | 233 | 0.232 | 0.193 | 0.200 | 975 | 235792 |
| native/C2/0013 | MAIN | 50 | 44020 | 129 | 0.312 | 0.261 | 0.268 | 796 | 160604 |
| native/C2/0013 | POOL | 50 | 44020 | 401 | 0.208 | 0.180 | 0.183 | 3229 | 597790 |
| native/C2/0019 | MAIN | 110 | 310850 | 483 | 0.245 | 0.194 | 0.205 | 2984 | 451322 |
| native/C2/0019 | POOL | 110 | 310850 | 573 | 0.210 | 0.175 | 0.182 | 2984 | 569902 |
| native/C5/0005 | MAIN | 61 | 63379 | 114 | 0.220 | 0.177 | 0.185 | 473 | 120142 |
| native/C5/0005 | POOL | 61 | 63379 | 110 | 0.185 | 0.161 | 0.166 | 473 | 120142 |
| native/C5/0011 | MAIN | 73 | 182573 | 222 | 0.255 | 0.186 | 0.201 | 975 | 220700 |
| native/C5/0011 | POOL | 73 | 182573 | 233 | 0.187 | 0.178 | 0.172 | 975 | 235792 |
| native/C5/0013 | MAIN | 50 | 44020 | 127 | 0.323 | 0.249 | 0.271 | 796 | 161990 |
| native/C5/0013 | POOL | 50 | 44020 | 401 | 0.209 | 0.205 | 0.199 | 3229 | 597790 |
| native/C5/0019 | MAIN | 110 | 310850 | 432 | 0.263 | 0.194 | 0.205 | 2984 | 458868 |
| native/C5/0019 | POOL | 110 | 310850 | 573 | 0.197 | 0.180 | 0.178 | 2984 | 569902 |

| 方向 | 配置 | 切面 | HOTA |
|---|---|---|---|
| C2 | BASE | side | 35.822 |
| C2 | BASE | car | 34.975 |
| C2 | BASE | heading | 29.824 |
| C2 | BASE | motion | 28.429 |
| C2 | BASE | pedestrian | 33.059 |
| C2 | POOL | side | 32.105 |
| C2 | POOL | car | 27.515 |
| C2 | POOL | heading | 23.428 |
| C2 | POOL | motion | 22.203 |
| C2 | POOL | pedestrian | 32.591 |
| C2 | NOW__MAIN_AT_POOL | side | 29.061 |
| C2 | NOW__MAIN_AT_POOL | car | 25.713 |
| C2 | NOW__MAIN_AT_POOL | heading | 23.428 |
| C2 | NOW__MAIN_AT_POOL | motion | 20.709 |
| C2 | NOW__MAIN_AT_POOL | pedestrian | 31.559 |
| C2 | NOW__POOL_AT_MAIN | side | 33.680 |
| C2 | NOW__POOL_AT_MAIN | car | 33.168 |
| C2 | NOW__POOL_AT_MAIN | heading | 29.824 |
| C2 | NOW__POOL_AT_MAIN | motion | 27.065 |
| C2 | NOW__POOL_AT_MAIN | pedestrian | 32.520 |
| C2 | NOW__MAIN_AT_MAIN | side | 32.896 |
| C2 | NOW__MAIN_AT_MAIN | car | 32.810 |
| C2 | NOW__MAIN_AT_MAIN | heading | 29.824 |
| C2 | NOW__MAIN_AT_MAIN | motion | 26.561 |
| C2 | NOW__MAIN_AT_MAIN | pedestrian | 32.067 |
| C2 | ALIAS__MAIN_AT_POOL | side | 29.166 |
| C2 | ALIAS__MAIN_AT_POOL | car | 25.836 |
| C2 | ALIAS__MAIN_AT_POOL | heading | 23.428 |
| C2 | ALIAS__MAIN_AT_POOL | motion | 20.747 |
| C2 | ALIAS__MAIN_AT_POOL | pedestrian | 31.594 |
| C2 | ALIAS__POOL_AT_MAIN | side | 33.739 |
| C2 | ALIAS__POOL_AT_MAIN | car | 33.246 |
| C2 | ALIAS__POOL_AT_MAIN | heading | 29.824 |
| C2 | ALIAS__POOL_AT_MAIN | motion | 27.092 |
| C2 | ALIAS__POOL_AT_MAIN | pedestrian | 32.545 |
| C2 | ALIAS__MAIN_AT_MAIN | side | 33.022 |
| C2 | ALIAS__MAIN_AT_MAIN | car | 32.970 |
| C2 | ALIAS__MAIN_AT_MAIN | heading | 29.824 |
| C2 | ALIAS__MAIN_AT_MAIN | motion | 26.682 |
| C2 | ALIAS__MAIN_AT_MAIN | pedestrian | 32.130 |
| C2 | FACTOR__MAIN_AT_POOL | side | 29.342 |
| C2 | FACTOR__MAIN_AT_POOL | car | 25.958 |
| C2 | FACTOR__MAIN_AT_POOL | heading | 23.428 |
| C2 | FACTOR__MAIN_AT_POOL | motion | 20.920 |
| C2 | FACTOR__MAIN_AT_POOL | pedestrian | 31.605 |
| C2 | FACTOR__POOL_AT_MAIN | side | 33.759 |
| C2 | FACTOR__POOL_AT_MAIN | car | 33.258 |
| C2 | FACTOR__POOL_AT_MAIN | heading | 29.824 |
| C2 | FACTOR__POOL_AT_MAIN | motion | 27.154 |
| C2 | FACTOR__POOL_AT_MAIN | pedestrian | 32.568 |
| C2 | FACTOR__MAIN_AT_MAIN | side | 33.301 |
| C2 | FACTOR__MAIN_AT_MAIN | car | 33.163 |
| C2 | FACTOR__MAIN_AT_MAIN | heading | 29.824 |
| C2 | FACTOR__MAIN_AT_MAIN | motion | 26.817 |
| C2 | FACTOR__MAIN_AT_MAIN | pedestrian | 32.185 |
| C2 | SHAM__MAIN_AT_POOL | side | 29.845 |
| C2 | SHAM__MAIN_AT_POOL | car | 26.221 |
| C2 | SHAM__MAIN_AT_POOL | heading | 23.428 |
| C2 | SHAM__MAIN_AT_POOL | motion | 21.031 |
| C2 | SHAM__MAIN_AT_POOL | pedestrian | 31.741 |
| C2 | SHAM__POOL_AT_MAIN | side | 33.793 |
| C2 | SHAM__POOL_AT_MAIN | car | 33.027 |
| C2 | SHAM__POOL_AT_MAIN | heading | 29.824 |
| C2 | SHAM__POOL_AT_MAIN | motion | 26.983 |
| C2 | SHAM__POOL_AT_MAIN | pedestrian | 32.564 |
| C2 | SHAM__MAIN_AT_MAIN | side | 33.803 |
| C2 | SHAM__MAIN_AT_MAIN | car | 33.662 |
| C2 | SHAM__MAIN_AT_MAIN | heading | 29.824 |
| C2 | SHAM__MAIN_AT_MAIN | motion | 27.310 |
| C2 | SHAM__MAIN_AT_MAIN | pedestrian | 32.298 |
| C2 | ADAPT__MAIN_AT_POOL | side | 29.409 |
| C2 | ADAPT__MAIN_AT_POOL | car | 25.990 |
| C2 | ADAPT__MAIN_AT_POOL | heading | 23.428 |
| C2 | ADAPT__MAIN_AT_POOL | motion | 20.908 |
| C2 | ADAPT__MAIN_AT_POOL | pedestrian | 31.635 |
| C2 | ADAPT__POOL_AT_MAIN | side | 33.761 |
| C2 | ADAPT__POOL_AT_MAIN | car | 33.244 |
| C2 | ADAPT__POOL_AT_MAIN | heading | 29.824 |
| C2 | ADAPT__POOL_AT_MAIN | motion | 27.156 |
| C2 | ADAPT__POOL_AT_MAIN | pedestrian | 32.565 |
| C2 | ADAPT__MAIN_AT_MAIN | side | 33.346 |
| C2 | ADAPT__MAIN_AT_MAIN | car | 33.191 |
| C2 | ADAPT__MAIN_AT_MAIN | heading | 29.824 |
| C2 | ADAPT__MAIN_AT_MAIN | motion | 26.794 |
| C2 | ADAPT__MAIN_AT_MAIN | pedestrian | 32.217 |
| C5 | BASE | side | 34.620 |
| C5 | BASE | car | 35.774 |
| C5 | BASE | heading | 31.290 |
| C5 | BASE | motion | 29.764 |
| C5 | BASE | pedestrian | 33.068 |
| C5 | POOL | side | 33.553 |
| C5 | POOL | car | 33.477 |
| C5 | POOL | heading | 28.981 |
| C5 | POOL | motion | 29.517 |
| C5 | POOL | pedestrian | 33.576 |
| C5 | NOW__MAIN_AT_POOL | side | 30.873 |
| C5 | NOW__MAIN_AT_POOL | car | 31.774 |
| C5 | NOW__MAIN_AT_POOL | heading | 28.981 |
| C5 | NOW__MAIN_AT_POOL | motion | 27.823 |
| C5 | NOW__MAIN_AT_POOL | pedestrian | 32.811 |
| C5 | NOW__POOL_AT_MAIN | side | 33.346 |
| C5 | NOW__POOL_AT_MAIN | car | 34.966 |
| C5 | NOW__POOL_AT_MAIN | heading | 31.290 |
| C5 | NOW__POOL_AT_MAIN | motion | 29.580 |
| C5 | NOW__POOL_AT_MAIN | pedestrian | 32.852 |
| C5 | NOW__MAIN_AT_MAIN | side | 32.553 |
| C5 | NOW__MAIN_AT_MAIN | car | 34.364 |
| C5 | NOW__MAIN_AT_MAIN | heading | 31.290 |
| C5 | NOW__MAIN_AT_MAIN | motion | 28.520 |
| C5 | NOW__MAIN_AT_MAIN | pedestrian | 32.593 |
| C5 | ALIAS__MAIN_AT_POOL | side | 31.085 |
| C5 | ALIAS__MAIN_AT_POOL | car | 31.917 |
| C5 | ALIAS__MAIN_AT_POOL | heading | 28.981 |
| C5 | ALIAS__MAIN_AT_POOL | motion | 27.876 |
| C5 | ALIAS__MAIN_AT_POOL | pedestrian | 32.855 |
| C5 | ALIAS__POOL_AT_MAIN | side | 33.418 |
| C5 | ALIAS__POOL_AT_MAIN | car | 34.984 |
| C5 | ALIAS__POOL_AT_MAIN | heading | 31.290 |
| C5 | ALIAS__POOL_AT_MAIN | motion | 29.605 |
| C5 | ALIAS__POOL_AT_MAIN | pedestrian | 32.867 |
| C5 | ALIAS__MAIN_AT_MAIN | side | 32.760 |
| C5 | ALIAS__MAIN_AT_MAIN | car | 34.549 |
| C5 | ALIAS__MAIN_AT_MAIN | heading | 31.290 |
| C5 | ALIAS__MAIN_AT_MAIN | motion | 28.531 |
| C5 | ALIAS__MAIN_AT_MAIN | pedestrian | 32.630 |
| C5 | FACTOR__MAIN_AT_POOL | side | 31.197 |
| C5 | FACTOR__MAIN_AT_POOL | car | 31.980 |
| C5 | FACTOR__MAIN_AT_POOL | heading | 28.981 |
| C5 | FACTOR__MAIN_AT_POOL | motion | 27.952 |
| C5 | FACTOR__MAIN_AT_POOL | pedestrian | 32.893 |
| C5 | FACTOR__POOL_AT_MAIN | side | 33.558 |
| C5 | FACTOR__POOL_AT_MAIN | car | 35.081 |
| C5 | FACTOR__POOL_AT_MAIN | heading | 31.290 |
| C5 | FACTOR__POOL_AT_MAIN | motion | 29.622 |
| C5 | FACTOR__POOL_AT_MAIN | pedestrian | 32.865 |
| C5 | FACTOR__MAIN_AT_MAIN | side | 32.933 |
| C5 | FACTOR__MAIN_AT_MAIN | car | 34.692 |
| C5 | FACTOR__MAIN_AT_MAIN | heading | 31.290 |
| C5 | FACTOR__MAIN_AT_MAIN | motion | 28.688 |
| C5 | FACTOR__MAIN_AT_MAIN | pedestrian | 32.671 |
| C5 | SHAM__MAIN_AT_POOL | side | 31.395 |
| C5 | SHAM__MAIN_AT_POOL | car | 31.983 |
| C5 | SHAM__MAIN_AT_POOL | heading | 28.981 |
| C5 | SHAM__MAIN_AT_POOL | motion | 27.830 |
| C5 | SHAM__MAIN_AT_POOL | pedestrian | 32.897 |
| C5 | SHAM__POOL_AT_MAIN | side | 33.277 |
| C5 | SHAM__POOL_AT_MAIN | car | 34.605 |
| C5 | SHAM__POOL_AT_MAIN | heading | 31.290 |
| C5 | SHAM__POOL_AT_MAIN | motion | 28.852 |
| C5 | SHAM__POOL_AT_MAIN | pedestrian | 32.874 |
| C5 | SHAM__MAIN_AT_MAIN | side | 33.220 |
| C5 | SHAM__MAIN_AT_MAIN | car | 34.771 |
| C5 | SHAM__MAIN_AT_MAIN | heading | 31.290 |
| C5 | SHAM__MAIN_AT_MAIN | motion | 28.836 |
| C5 | SHAM__MAIN_AT_MAIN | pedestrian | 32.756 |
| C5 | ADAPT__MAIN_AT_POOL | side | 31.234 |
| C5 | ADAPT__MAIN_AT_POOL | car | 32.028 |
| C5 | ADAPT__MAIN_AT_POOL | heading | 28.981 |
| C5 | ADAPT__MAIN_AT_POOL | motion | 28.014 |
| C5 | ADAPT__MAIN_AT_POOL | pedestrian | 32.894 |
| C5 | ADAPT__POOL_AT_MAIN | side | 33.564 |
| C5 | ADAPT__POOL_AT_MAIN | car | 35.103 |
| C5 | ADAPT__POOL_AT_MAIN | heading | 31.290 |
| C5 | ADAPT__POOL_AT_MAIN | motion | 29.667 |
| C5 | ADAPT__POOL_AT_MAIN | pedestrian | 32.841 |
| C5 | ADAPT__MAIN_AT_MAIN | side | 33.008 |
| C5 | ADAPT__MAIN_AT_MAIN | car | 34.767 |
| C5 | ADAPT__MAIN_AT_MAIN | heading | 31.290 |
| C5 | ADAPT__MAIN_AT_MAIN | motion | 28.750 |
| C5 | ADAPT__MAIN_AT_MAIN | pedestrian | 32.676 |

| 视频 | BASE | POOL | NOW__MAIN_AT_POOL | NOW__POOL_AT_MAIN | NOW__MAIN_AT_MAIN | ALIAS__MAIN_AT_POOL | ALIAS__POOL_AT_MAIN | ALIAS__MAIN_AT_MAIN | FACTOR__MAIN_AT_POOL | FACTOR__POOL_AT_MAIN | FACTOR__MAIN_AT_MAIN | SHAM__MAIN_AT_POOL | SHAM__POOL_AT_MAIN | SHAM__MAIN_AT_MAIN | ADAPT__MAIN_AT_POOL | ADAPT__POOL_AT_MAIN | ADAPT__MAIN_AT_MAIN |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C2/0005 | 37.906 | 27.545 | 26.911 | 35.860 | 35.908 | 27.098 | 35.863 | 36.244 | 27.139 | 35.874 | 36.379 | 27.238 | 35.771 | 37.017 | 27.157 | 35.831 | 36.451 |
| C2/0011 | 34.273 | 28.115 | 25.793 | 32.466 | 31.925 | 25.895 | 32.564 | 32.017 | 26.048 | 32.559 | 32.250 | 26.422 | 32.280 | 32.695 | 26.087 | 32.555 | 32.264 |
| C2/0013 | 36.562 | 35.781 | 33.462 | 35.823 | 34.297 | 33.545 | 35.980 | 34.406 | 33.592 | 35.929 | 34.472 | 34.217 | 36.005 | 35.060 | 33.625 | 35.887 | 34.511 |
| C2/0019 | 32.538 | 31.743 | 30.905 | 32.003 | 31.719 | 30.936 | 32.017 | 31.783 | 30.945 | 32.057 | 31.835 | 30.996 | 32.032 | 31.902 | 30.974 | 32.060 | 31.865 |
| C5/0005 | 41.222 | 34.635 | 33.904 | 40.308 | 40.063 | 33.965 | 40.258 | 40.227 | 33.902 | 40.355 | 40.353 | 34.042 | 39.963 | 40.547 | 33.863 | 40.341 | 40.383 |
| C5/0011 | 34.471 | 33.546 | 31.275 | 33.694 | 32.882 | 31.453 | 33.727 | 33.080 | 31.579 | 33.847 | 33.242 | 31.553 | 33.253 | 33.268 | 31.669 | 33.884 | 33.341 |
| C5/0013 | 35.213 | 37.997 | 36.235 | 34.315 | 33.643 | 36.412 | 34.530 | 33.808 | 36.405 | 34.461 | 33.806 | 36.820 | 34.548 | 34.304 | 36.406 | 34.408 | 33.811 |
| C5/0019 | 32.630 | 32.793 | 32.172 | 32.485 | 32.302 | 32.204 | 32.477 | 32.326 | 32.246 | 32.478 | 32.372 | 32.181 | 32.492 | 32.405 | 32.248 | 32.459 | 32.377 |

生成阶段 15.05 秒，首次独立官评加真值归因 105.42 秒，后续校验封存明细并重出汇总用时 29.25 秒。全量范围仍使用旧公开的实际成本。KITTI 只报告点估计。

固定 pooled 数量时，递归因子比原排名略高，C2 仍低于循环错配，C5 的优势也很小。两向均低于同人数 pooled。既有目标域配平中，0013 的 pooled 使用更多视觉调用，本文保持原账本并逐视频列出成本。当前结果只检验属性成分能否从现有分数独立恢复。相邻研究涵盖属性与对象的条件相依性。 [Conditional Probability Framework](https://openaccess.thecvf.com/content/ICCV2025/html/Wu_A_Conditional_Probability_Framework_for_Compositional_Zero-shot_Learning_ICCV_2025_paper.html)

[实验登记](face_kitti_factor_holdout_20261203_PROTOCOL.md)
