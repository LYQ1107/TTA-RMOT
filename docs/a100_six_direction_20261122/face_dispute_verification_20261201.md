# 在两个真实候选之间，教师复核能解决多少分歧

真实强学生上每个有分歧的帧只提一对。递归臂相对先前名单净恢复为正的方向数为 3/6，较同计费轮换每对恢复量的宏均值差为 0.006345254591743198，正式时钟先导门槛为 False。

| 方向 | 起点 | 范围 | 决策 | 分歧对 | 该换 | 应留 | 任一相同 | 实际换 | 纠正 | 误换 | 净恢复 | 真假混合对准确率 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C1 | PARENT | ONE | AUDIT_RSI | 29 | 0 | 5 | 24 | 6 | 0 | 0 | 0 | 1.000 |
| C2 | PARENT | ONE | AUDIT_RSI | 27 | 2 | 10 | 15 | 10 | 2 | 2 | 0 | 0.833 |
| C3 | PARENT | ONE | AUDIT_RSI | 118 | 19 | 50 | 49 | 46 | 18 | 6 | 12 | 0.899 |
| C4 | PARENT | ONE | AUDIT_RSI | 119 | 16 | 28 | 75 | 40 | 11 | 4 | 7 | 0.795 |
| C5 | PARENT | ONE | AUDIT_RSI | 28 | 3 | 9 | 16 | 15 | 2 | 3 | -1 | 0.667 |
| C6 | PARENT | ONE | AUDIT_RSI | 38 | 3 | 4 | 31 | 13 | 2 | 0 | 2 | 0.857 |

## 全部分歧与视野对照

| 方向 | 起点 | 范围 | 决策 | 分歧对 | 该换 | 应留 | 任一相同 | 实际换 | 纠正 | 误换 | 净恢复 | 真假混合对准确率 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C1 | MEAN | ALL | KEEP | 126 | 7 | 13 | 106 | 0 | 0 | 0 | 0 | 0.650 |
| C1 | MEAN | ALL | ALWAYS | 126 | 7 | 13 | 106 | 126 | 7 | 13 | -6 | 0.350 |
| C1 | MEAN | ALL | CROP_PAIR | 126 | 7 | 13 | 106 | 44 | 7 | 0 | 7 | 1.000 |
| C1 | MEAN | ALL | CROP_ENTER | 126 | 7 | 13 | 106 | 38 | 6 | 1 | 5 | 0.900 |
| C1 | MEAN | ALL | CROP_EXIT | 126 | 7 | 13 | 106 | 67 | 2 | 2 | 0 | 0.650 |
| C1 | MEAN | ALL | FRAME_BOX_PAIR | 126 | 7 | 13 | 106 | 47 | 7 | 0 | 7 | 1.000 |
| C1 | MEAN | ALL | FRAME_BOX_ENTER | 126 | 7 | 13 | 106 | 49 | 6 | 1 | 5 | 0.900 |
| C1 | MEAN | ALL | FRAME_BOX_EXIT | 126 | 7 | 13 | 106 | 69 | 4 | 5 | -1 | 0.600 |
| C1 | MEAN | ALL | CLIP_PAIR | 126 | 7 | 13 | 106 | 49 | 7 | 0 | 7 | 1.000 |
| C1 | MEAN | ALL | CLIP_ENTER | 126 | 7 | 13 | 106 | 51 | 7 | 3 | 4 | 0.850 |
| C1 | MEAN | ALL | CLIP_EXIT | 126 | 7 | 13 | 106 | 55 | 3 | 1 | 2 | 0.750 |
| C1 | MEAN | ALL | AUDIT_FRAME | 126 | 7 | 13 | 106 | 47 | 7 | 0 | 7 | 1.000 |
| C1 | MEAN | ALL | AUDIT_CLIP | 126 | 7 | 13 | 106 | 49 | 7 | 0 | 7 | 1.000 |
| C1 | MEAN | ALL | AUDIT_CYCLE | 126 | 7 | 13 | 106 | 46 | 7 | 0 | 7 | 1.000 |
| C1 | MEAN | ALL | AUDIT_RSI | 126 | 7 | 13 | 106 | 45 | 7 | 0 | 7 | 1.000 |
| C1 | MEAN | ONE | KEEP | 29 | 4 | 2 | 23 | 0 | 0 | 0 | 0 | 0.333 |
| C1 | MEAN | ONE | ALWAYS | 29 | 4 | 2 | 23 | 29 | 4 | 2 | 2 | 0.667 |
| C1 | MEAN | ONE | CROP_PAIR | 29 | 4 | 2 | 23 | 13 | 4 | 0 | 4 | 1.000 |
| C1 | MEAN | ONE | CROP_ENTER | 29 | 4 | 2 | 23 | 7 | 3 | 0 | 3 | 0.833 |
| C1 | MEAN | ONE | CROP_EXIT | 29 | 4 | 2 | 23 | 16 | 1 | 0 | 1 | 0.500 |
| C1 | MEAN | ONE | FRAME_BOX_PAIR | 29 | 4 | 2 | 23 | 13 | 4 | 0 | 4 | 1.000 |
| C1 | MEAN | ONE | FRAME_BOX_ENTER | 29 | 4 | 2 | 23 | 12 | 3 | 0 | 3 | 0.833 |
| C1 | MEAN | ONE | FRAME_BOX_EXIT | 29 | 4 | 2 | 23 | 21 | 3 | 1 | 2 | 0.667 |
| C1 | MEAN | ONE | CLIP_PAIR | 29 | 4 | 2 | 23 | 14 | 4 | 0 | 4 | 1.000 |
| C1 | MEAN | ONE | CLIP_ENTER | 29 | 4 | 2 | 23 | 17 | 4 | 0 | 4 | 1.000 |
| C1 | MEAN | ONE | CLIP_EXIT | 29 | 4 | 2 | 23 | 13 | 2 | 0 | 2 | 0.667 |
| C1 | MEAN | ONE | AUDIT_FRAME | 29 | 4 | 2 | 23 | 13 | 4 | 0 | 4 | 1.000 |
| C1 | MEAN | ONE | AUDIT_CLIP | 29 | 4 | 2 | 23 | 14 | 4 | 0 | 4 | 1.000 |
| C1 | MEAN | ONE | AUDIT_CYCLE | 29 | 4 | 2 | 23 | 14 | 4 | 0 | 4 | 1.000 |
| C1 | MEAN | ONE | AUDIT_RSI | 29 | 4 | 2 | 23 | 11 | 4 | 0 | 4 | 1.000 |
| C1 | PARENT | ALL | KEEP | 157 | 2 | 19 | 136 | 0 | 0 | 0 | 0 | 0.905 |
| C1 | PARENT | ALL | ALWAYS | 157 | 2 | 19 | 136 | 157 | 2 | 19 | -17 | 0.095 |
| C1 | PARENT | ALL | CROP_PAIR | 157 | 2 | 19 | 136 | 51 | 2 | 1 | 1 | 0.952 |
| C1 | PARENT | ALL | CROP_ENTER | 157 | 2 | 19 | 136 | 39 | 2 | 3 | -1 | 0.857 |
| C1 | PARENT | ALL | CROP_EXIT | 157 | 2 | 19 | 136 | 90 | 2 | 4 | -2 | 0.810 |
| C1 | PARENT | ALL | FRAME_BOX_PAIR | 157 | 2 | 19 | 136 | 51 | 2 | 0 | 2 | 1.000 |
| C1 | PARENT | ALL | FRAME_BOX_ENTER | 157 | 2 | 19 | 136 | 46 | 1 | 3 | -2 | 0.810 |
| C1 | PARENT | ALL | FRAME_BOX_EXIT | 157 | 2 | 19 | 136 | 87 | 2 | 9 | -7 | 0.571 |
| C1 | PARENT | ALL | CLIP_PAIR | 157 | 2 | 19 | 136 | 50 | 2 | 0 | 2 | 1.000 |
| C1 | PARENT | ALL | CLIP_ENTER | 157 | 2 | 19 | 136 | 56 | 2 | 4 | -2 | 0.810 |
| C1 | PARENT | ALL | CLIP_EXIT | 157 | 2 | 19 | 136 | 65 | 2 | 2 | 0 | 0.905 |
| C1 | PARENT | ALL | AUDIT_FRAME | 157 | 2 | 19 | 136 | 51 | 2 | 0 | 2 | 1.000 |
| C1 | PARENT | ALL | AUDIT_CLIP | 157 | 2 | 19 | 136 | 50 | 2 | 0 | 2 | 1.000 |
| C1 | PARENT | ALL | AUDIT_CYCLE | 157 | 2 | 19 | 136 | 47 | 2 | 0 | 2 | 1.000 |
| C1 | PARENT | ALL | AUDIT_RSI | 157 | 2 | 19 | 136 | 45 | 2 | 0 | 2 | 1.000 |
| C1 | PARENT | ONE | KEEP | 29 | 0 | 5 | 24 | 0 | 0 | 0 | 0 | 1.000 |
| C1 | PARENT | ONE | ALWAYS | 29 | 0 | 5 | 24 | 29 | 0 | 5 | -5 | 0.000 |
| C1 | PARENT | ONE | CROP_PAIR | 29 | 0 | 5 | 24 | 8 | 0 | 1 | -1 | 0.800 |
| C1 | PARENT | ONE | CROP_ENTER | 29 | 0 | 5 | 24 | 4 | 0 | 1 | -1 | 0.800 |
| C1 | PARENT | ONE | CROP_EXIT | 29 | 0 | 5 | 24 | 19 | 0 | 2 | -2 | 0.600 |
| C1 | PARENT | ONE | FRAME_BOX_PAIR | 29 | 0 | 5 | 24 | 6 | 0 | 0 | 0 | 1.000 |
| C1 | PARENT | ONE | FRAME_BOX_ENTER | 29 | 0 | 5 | 24 | 9 | 0 | 1 | -1 | 0.800 |
| C1 | PARENT | ONE | FRAME_BOX_EXIT | 29 | 0 | 5 | 24 | 17 | 0 | 4 | -4 | 0.200 |
| C1 | PARENT | ONE | CLIP_PAIR | 29 | 0 | 5 | 24 | 9 | 0 | 0 | 0 | 1.000 |
| C1 | PARENT | ONE | CLIP_ENTER | 29 | 0 | 5 | 24 | 10 | 0 | 1 | -1 | 0.800 |
| C1 | PARENT | ONE | CLIP_EXIT | 29 | 0 | 5 | 24 | 14 | 0 | 0 | 0 | 1.000 |
| C1 | PARENT | ONE | AUDIT_FRAME | 29 | 0 | 5 | 24 | 6 | 0 | 0 | 0 | 1.000 |
| C1 | PARENT | ONE | AUDIT_CLIP | 29 | 0 | 5 | 24 | 9 | 0 | 0 | 0 | 1.000 |
| C1 | PARENT | ONE | AUDIT_CYCLE | 29 | 0 | 5 | 24 | 7 | 0 | 0 | 0 | 1.000 |
| C1 | PARENT | ONE | AUDIT_RSI | 29 | 0 | 5 | 24 | 6 | 0 | 0 | 0 | 1.000 |
| C2 | MEAN | ALL | KEEP | 645 | 89 | 77 | 479 | 0 | 0 | 0 | 0 | 0.464 |
| C2 | MEAN | ALL | ALWAYS | 645 | 89 | 77 | 479 | 645 | 89 | 77 | 12 | 0.536 |
| C2 | MEAN | ALL | CROP_PAIR | 645 | 89 | 77 | 479 | 316 | 60 | 20 | 40 | 0.705 |
| C2 | MEAN | ALL | CROP_ENTER | 645 | 89 | 77 | 479 | 189 | 49 | 25 | 24 | 0.608 |
| C2 | MEAN | ALL | CROP_EXIT | 645 | 89 | 77 | 479 | 428 | 58 | 29 | 29 | 0.639 |
| C2 | MEAN | ALL | FRAME_BOX_PAIR | 645 | 89 | 77 | 479 | 346 | 76 | 23 | 53 | 0.783 |
| C2 | MEAN | ALL | FRAME_BOX_ENTER | 645 | 89 | 77 | 479 | 258 | 72 | 29 | 43 | 0.723 |
| C2 | MEAN | ALL | FRAME_BOX_EXIT | 645 | 89 | 77 | 479 | 403 | 46 | 30 | 16 | 0.560 |
| C2 | MEAN | ALL | CLIP_PAIR | 645 | 89 | 77 | 479 | 345 | 65 | 23 | 42 | 0.717 |
| C2 | MEAN | ALL | CLIP_ENTER | 645 | 89 | 77 | 479 | 310 | 69 | 31 | 38 | 0.693 |
| C2 | MEAN | ALL | CLIP_EXIT | 645 | 89 | 77 | 479 | 358 | 49 | 19 | 30 | 0.645 |
| C2 | MEAN | ALL | AUDIT_FRAME | 645 | 89 | 77 | 479 | 346 | 76 | 23 | 53 | 0.783 |
| C2 | MEAN | ALL | AUDIT_CLIP | 645 | 89 | 77 | 479 | 345 | 65 | 23 | 42 | 0.717 |
| C2 | MEAN | ALL | AUDIT_CYCLE | 645 | 89 | 77 | 479 | 335 | 69 | 23 | 46 | 0.741 |
| C2 | MEAN | ALL | AUDIT_RSI | 645 | 89 | 77 | 479 | 338 | 69 | 23 | 46 | 0.741 |
| C2 | MEAN | ONE | KEEP | 27 | 6 | 3 | 18 | 0 | 0 | 0 | 0 | 0.333 |
| C2 | MEAN | ONE | ALWAYS | 27 | 6 | 3 | 18 | 27 | 6 | 3 | 3 | 0.667 |
| C2 | MEAN | ONE | CROP_PAIR | 27 | 6 | 3 | 18 | 12 | 4 | 1 | 3 | 0.667 |
| C2 | MEAN | ONE | CROP_ENTER | 27 | 6 | 3 | 18 | 8 | 2 | 1 | 1 | 0.444 |
| C2 | MEAN | ONE | CROP_EXIT | 27 | 6 | 3 | 18 | 16 | 6 | 1 | 5 | 0.889 |
| C2 | MEAN | ONE | FRAME_BOX_PAIR | 27 | 6 | 3 | 18 | 14 | 4 | 1 | 3 | 0.667 |
| C2 | MEAN | ONE | FRAME_BOX_ENTER | 27 | 6 | 3 | 18 | 15 | 4 | 1 | 3 | 0.667 |
| C2 | MEAN | ONE | FRAME_BOX_EXIT | 27 | 6 | 3 | 18 | 11 | 2 | 1 | 1 | 0.444 |
| C2 | MEAN | ONE | CLIP_PAIR | 27 | 6 | 3 | 18 | 17 | 6 | 1 | 5 | 0.889 |
| C2 | MEAN | ONE | CLIP_ENTER | 27 | 6 | 3 | 18 | 17 | 6 | 1 | 5 | 0.889 |
| C2 | MEAN | ONE | CLIP_EXIT | 27 | 6 | 3 | 18 | 16 | 5 | 1 | 4 | 0.778 |
| C2 | MEAN | ONE | AUDIT_FRAME | 27 | 6 | 3 | 18 | 14 | 4 | 1 | 3 | 0.667 |
| C2 | MEAN | ONE | AUDIT_CLIP | 27 | 6 | 3 | 18 | 17 | 6 | 1 | 5 | 0.889 |
| C2 | MEAN | ONE | AUDIT_CYCLE | 27 | 6 | 3 | 18 | 18 | 5 | 1 | 4 | 0.778 |
| C2 | MEAN | ONE | AUDIT_RSI | 27 | 6 | 3 | 18 | 17 | 6 | 1 | 5 | 0.889 |
| C2 | PARENT | ALL | KEEP | 721 | 60 | 156 | 505 | 0 | 0 | 0 | 0 | 0.722 |
| C2 | PARENT | ALL | ALWAYS | 721 | 60 | 156 | 505 | 721 | 60 | 156 | -96 | 0.278 |
| C2 | PARENT | ALL | CROP_PAIR | 721 | 60 | 156 | 505 | 325 | 40 | 42 | -2 | 0.713 |
| C2 | PARENT | ALL | CROP_ENTER | 721 | 60 | 156 | 505 | 200 | 37 | 51 | -14 | 0.657 |
| C2 | PARENT | ALL | CROP_EXIT | 721 | 60 | 156 | 505 | 447 | 40 | 57 | -17 | 0.644 |
| C2 | PARENT | ALL | FRAME_BOX_PAIR | 721 | 60 | 156 | 505 | 263 | 40 | 30 | 10 | 0.769 |
| C2 | PARENT | ALL | FRAME_BOX_ENTER | 721 | 60 | 156 | 505 | 257 | 43 | 68 | -25 | 0.606 |
| C2 | PARENT | ALL | FRAME_BOX_EXIT | 721 | 60 | 156 | 505 | 393 | 30 | 34 | -4 | 0.704 |
| C2 | PARENT | ALL | CLIP_PAIR | 721 | 60 | 156 | 505 | 327 | 43 | 43 | 0 | 0.722 |
| C2 | PARENT | ALL | CLIP_ENTER | 721 | 60 | 156 | 505 | 307 | 44 | 70 | -26 | 0.602 |
| C2 | PARENT | ALL | CLIP_EXIT | 721 | 60 | 156 | 505 | 370 | 36 | 29 | 7 | 0.755 |
| C2 | PARENT | ALL | AUDIT_FRAME | 721 | 60 | 156 | 505 | 263 | 40 | 30 | 10 | 0.769 |
| C2 | PARENT | ALL | AUDIT_CLIP | 721 | 60 | 156 | 505 | 327 | 43 | 43 | 0 | 0.722 |
| C2 | PARENT | ALL | AUDIT_CYCLE | 721 | 60 | 156 | 505 | 280 | 40 | 32 | 8 | 0.759 |
| C2 | PARENT | ALL | AUDIT_RSI | 721 | 60 | 156 | 505 | 271 | 41 | 32 | 9 | 0.764 |
| C2 | PARENT | ONE | KEEP | 27 | 2 | 10 | 15 | 0 | 0 | 0 | 0 | 0.833 |
| C2 | PARENT | ONE | ALWAYS | 27 | 2 | 10 | 15 | 27 | 2 | 10 | -8 | 0.167 |
| C2 | PARENT | ONE | CROP_PAIR | 27 | 2 | 10 | 15 | 11 | 1 | 1 | 0 | 0.833 |
| C2 | PARENT | ONE | CROP_ENTER | 27 | 2 | 10 | 15 | 10 | 2 | 2 | 0 | 0.833 |
| C2 | PARENT | ONE | CROP_EXIT | 27 | 2 | 10 | 15 | 13 | 0 | 3 | -3 | 0.583 |
| C2 | PARENT | ONE | FRAME_BOX_PAIR | 27 | 2 | 10 | 15 | 8 | 1 | 2 | -1 | 0.750 |
| C2 | PARENT | ONE | FRAME_BOX_ENTER | 27 | 2 | 10 | 15 | 12 | 0 | 4 | -4 | 0.500 |
| C2 | PARENT | ONE | FRAME_BOX_EXIT | 27 | 2 | 10 | 15 | 10 | 1 | 2 | -1 | 0.750 |
| C2 | PARENT | ONE | CLIP_PAIR | 27 | 2 | 10 | 15 | 14 | 2 | 3 | -1 | 0.750 |
| C2 | PARENT | ONE | CLIP_ENTER | 27 | 2 | 10 | 15 | 16 | 2 | 4 | -2 | 0.667 |
| C2 | PARENT | ONE | CLIP_EXIT | 27 | 2 | 10 | 15 | 12 | 0 | 2 | -2 | 0.667 |
| C2 | PARENT | ONE | AUDIT_FRAME | 27 | 2 | 10 | 15 | 8 | 1 | 2 | -1 | 0.750 |
| C2 | PARENT | ONE | AUDIT_CLIP | 27 | 2 | 10 | 15 | 14 | 2 | 3 | -1 | 0.750 |
| C2 | PARENT | ONE | AUDIT_CYCLE | 27 | 2 | 10 | 15 | 8 | 1 | 2 | -1 | 0.750 |
| C2 | PARENT | ONE | AUDIT_RSI | 27 | 2 | 10 | 15 | 10 | 2 | 2 | 0 | 0.833 |
| C3 | MEAN | ALL | KEEP | 644 | 139 | 155 | 350 | 0 | 0 | 0 | 0 | 0.527 |
| C3 | MEAN | ALL | ALWAYS | 644 | 139 | 155 | 350 | 644 | 139 | 155 | -16 | 0.473 |
| C3 | MEAN | ALL | CROP_PAIR | 644 | 139 | 155 | 350 | 283 | 117 | 16 | 101 | 0.871 |
| C3 | MEAN | ALL | CROP_ENTER | 644 | 139 | 155 | 350 | 383 | 134 | 58 | 76 | 0.786 |
| C3 | MEAN | ALL | CROP_EXIT | 644 | 139 | 155 | 350 | 242 | 78 | 5 | 73 | 0.776 |
| C3 | MEAN | ALL | FRAME_BOX_PAIR | 644 | 139 | 155 | 350 | 325 | 127 | 21 | 106 | 0.888 |
| C3 | MEAN | ALL | FRAME_BOX_ENTER | 644 | 139 | 155 | 350 | 408 | 123 | 71 | 52 | 0.704 |
| C3 | MEAN | ALL | FRAME_BOX_EXIT | 644 | 139 | 155 | 350 | 249 | 78 | 13 | 65 | 0.748 |
| C3 | MEAN | ALL | CLIP_PAIR | 644 | 139 | 155 | 350 | 256 | 107 | 13 | 94 | 0.847 |
| C3 | MEAN | ALL | CLIP_ENTER | 644 | 139 | 155 | 350 | 412 | 138 | 66 | 72 | 0.772 |
| C3 | MEAN | ALL | CLIP_EXIT | 644 | 139 | 155 | 350 | 223 | 68 | 4 | 64 | 0.745 |
| C3 | MEAN | ALL | AUDIT_FRAME | 644 | 139 | 155 | 350 | 325 | 127 | 21 | 106 | 0.888 |
| C3 | MEAN | ALL | AUDIT_CLIP | 644 | 139 | 155 | 350 | 256 | 107 | 13 | 94 | 0.847 |
| C3 | MEAN | ALL | AUDIT_CYCLE | 644 | 139 | 155 | 350 | 301 | 121 | 20 | 101 | 0.871 |
| C3 | MEAN | ALL | AUDIT_RSI | 644 | 139 | 155 | 350 | 289 | 116 | 16 | 100 | 0.867 |
| C3 | MEAN | ONE | KEEP | 116 | 29 | 26 | 61 | 0 | 0 | 0 | 0 | 0.473 |
| C3 | MEAN | ONE | ALWAYS | 116 | 29 | 26 | 61 | 116 | 29 | 26 | 3 | 0.527 |
| C3 | MEAN | ONE | CROP_PAIR | 116 | 29 | 26 | 61 | 57 | 27 | 3 | 24 | 0.909 |
| C3 | MEAN | ONE | CROP_ENTER | 116 | 29 | 26 | 61 | 79 | 29 | 12 | 17 | 0.782 |
| C3 | MEAN | ONE | CROP_EXIT | 116 | 29 | 26 | 61 | 35 | 15 | 0 | 15 | 0.745 |
| C3 | MEAN | ONE | FRAME_BOX_PAIR | 116 | 29 | 26 | 61 | 66 | 29 | 6 | 23 | 0.891 |
| C3 | MEAN | ONE | FRAME_BOX_ENTER | 116 | 29 | 26 | 61 | 80 | 25 | 13 | 12 | 0.691 |
| C3 | MEAN | ONE | FRAME_BOX_EXIT | 116 | 29 | 26 | 61 | 37 | 15 | 2 | 13 | 0.709 |
| C3 | MEAN | ONE | CLIP_PAIR | 116 | 29 | 26 | 61 | 50 | 22 | 1 | 21 | 0.855 |
| C3 | MEAN | ONE | CLIP_ENTER | 116 | 29 | 26 | 61 | 87 | 29 | 15 | 14 | 0.727 |
| C3 | MEAN | ONE | CLIP_EXIT | 116 | 29 | 26 | 61 | 36 | 13 | 0 | 13 | 0.709 |
| C3 | MEAN | ONE | AUDIT_FRAME | 116 | 29 | 26 | 61 | 66 | 29 | 6 | 23 | 0.891 |
| C3 | MEAN | ONE | AUDIT_CLIP | 116 | 29 | 26 | 61 | 50 | 22 | 1 | 21 | 0.855 |
| C3 | MEAN | ONE | AUDIT_CYCLE | 116 | 29 | 26 | 61 | 59 | 26 | 4 | 22 | 0.873 |
| C3 | MEAN | ONE | AUDIT_RSI | 116 | 29 | 26 | 61 | 64 | 29 | 3 | 26 | 0.945 |
| C3 | PARENT | ALL | KEEP | 758 | 75 | 329 | 354 | 0 | 0 | 0 | 0 | 0.814 |
| C3 | PARENT | ALL | ALWAYS | 758 | 75 | 329 | 354 | 758 | 75 | 329 | -254 | 0.186 |
| C3 | PARENT | ALL | CROP_PAIR | 758 | 75 | 329 | 354 | 210 | 58 | 31 | 27 | 0.881 |
| C3 | PARENT | ALL | CROP_ENTER | 758 | 75 | 329 | 354 | 382 | 69 | 111 | -42 | 0.710 |
| C3 | PARENT | ALL | CROP_EXIT | 758 | 75 | 329 | 354 | 178 | 37 | 8 | 29 | 0.886 |
| C3 | PARENT | ALL | FRAME_BOX_PAIR | 758 | 75 | 329 | 354 | 238 | 64 | 34 | 30 | 0.889 |
| C3 | PARENT | ALL | FRAME_BOX_ENTER | 758 | 75 | 329 | 354 | 406 | 61 | 128 | -67 | 0.649 |
| C3 | PARENT | ALL | FRAME_BOX_EXIT | 758 | 75 | 329 | 354 | 189 | 40 | 25 | 15 | 0.851 |
| C3 | PARENT | ALL | CLIP_PAIR | 758 | 75 | 329 | 354 | 182 | 54 | 22 | 32 | 0.894 |
| C3 | PARENT | ALL | CLIP_ENTER | 758 | 75 | 329 | 354 | 426 | 74 | 129 | -55 | 0.678 |
| C3 | PARENT | ALL | CLIP_EXIT | 758 | 75 | 329 | 354 | 145 | 31 | 8 | 23 | 0.871 |
| C3 | PARENT | ALL | AUDIT_FRAME | 758 | 75 | 329 | 354 | 238 | 64 | 34 | 30 | 0.889 |
| C3 | PARENT | ALL | AUDIT_CLIP | 758 | 75 | 329 | 354 | 182 | 54 | 22 | 32 | 0.894 |
| C3 | PARENT | ALL | AUDIT_CYCLE | 758 | 75 | 329 | 354 | 212 | 61 | 24 | 37 | 0.906 |
| C3 | PARENT | ALL | AUDIT_RSI | 758 | 75 | 329 | 354 | 217 | 63 | 24 | 39 | 0.911 |
| C3 | PARENT | ONE | KEEP | 118 | 19 | 50 | 49 | 0 | 0 | 0 | 0 | 0.725 |
| C3 | PARENT | ONE | ALWAYS | 118 | 19 | 50 | 49 | 118 | 19 | 50 | -31 | 0.275 |
| C3 | PARENT | ONE | CROP_PAIR | 118 | 19 | 50 | 49 | 43 | 17 | 9 | 8 | 0.841 |
| C3 | PARENT | ONE | CROP_ENTER | 118 | 19 | 50 | 49 | 77 | 18 | 25 | -7 | 0.623 |
| C3 | PARENT | ONE | CROP_EXIT | 118 | 19 | 50 | 49 | 30 | 14 | 1 | 13 | 0.913 |
| C3 | PARENT | ONE | FRAME_BOX_PAIR | 118 | 19 | 50 | 49 | 49 | 19 | 6 | 13 | 0.913 |
| C3 | PARENT | ONE | FRAME_BOX_ENTER | 118 | 19 | 50 | 49 | 78 | 18 | 25 | -7 | 0.623 |
| C3 | PARENT | ONE | FRAME_BOX_EXIT | 118 | 19 | 50 | 49 | 29 | 15 | 1 | 14 | 0.928 |
| C3 | PARENT | ONE | CLIP_PAIR | 118 | 19 | 50 | 49 | 38 | 18 | 5 | 13 | 0.913 |
| C3 | PARENT | ONE | CLIP_ENTER | 118 | 19 | 50 | 49 | 81 | 19 | 27 | -8 | 0.609 |
| C3 | PARENT | ONE | CLIP_EXIT | 118 | 19 | 50 | 49 | 29 | 15 | 1 | 14 | 0.928 |
| C3 | PARENT | ONE | AUDIT_FRAME | 118 | 19 | 50 | 49 | 49 | 19 | 6 | 13 | 0.913 |
| C3 | PARENT | ONE | AUDIT_CLIP | 118 | 19 | 50 | 49 | 38 | 18 | 5 | 13 | 0.913 |
| C3 | PARENT | ONE | AUDIT_CYCLE | 118 | 19 | 50 | 49 | 42 | 19 | 6 | 13 | 0.913 |
| C3 | PARENT | ONE | AUDIT_RSI | 118 | 19 | 50 | 49 | 46 | 18 | 6 | 12 | 0.899 |
| C4 | MEAN | ALL | KEEP | 865 | 189 | 183 | 493 | 0 | 0 | 0 | 0 | 0.492 |
| C4 | MEAN | ALL | ALWAYS | 865 | 189 | 183 | 493 | 865 | 189 | 183 | 6 | 0.508 |
| C4 | MEAN | ALL | CROP_PAIR | 865 | 189 | 183 | 493 | 389 | 154 | 25 | 129 | 0.839 |
| C4 | MEAN | ALL | CROP_ENTER | 865 | 189 | 183 | 493 | 634 | 185 | 76 | 109 | 0.785 |
| C4 | MEAN | ALL | CROP_EXIT | 865 | 189 | 183 | 493 | 218 | 100 | 4 | 96 | 0.750 |
| C4 | MEAN | ALL | FRAME_BOX_PAIR | 865 | 189 | 183 | 493 | 355 | 161 | 21 | 140 | 0.868 |
| C4 | MEAN | ALL | FRAME_BOX_ENTER | 865 | 189 | 183 | 493 | 662 | 182 | 89 | 93 | 0.742 |
| C4 | MEAN | ALL | FRAME_BOX_EXIT | 865 | 189 | 183 | 493 | 169 | 72 | 7 | 65 | 0.667 |
| C4 | MEAN | ALL | CLIP_PAIR | 865 | 189 | 183 | 493 | 276 | 141 | 12 | 129 | 0.839 |
| C4 | MEAN | ALL | CLIP_ENTER | 865 | 189 | 183 | 493 | 660 | 188 | 85 | 103 | 0.769 |
| C4 | MEAN | ALL | CLIP_EXIT | 865 | 189 | 183 | 493 | 205 | 97 | 2 | 95 | 0.747 |
| C4 | MEAN | ALL | AUDIT_FRAME | 865 | 189 | 183 | 493 | 355 | 161 | 21 | 140 | 0.868 |
| C4 | MEAN | ALL | AUDIT_CLIP | 865 | 189 | 183 | 493 | 276 | 141 | 12 | 129 | 0.839 |
| C4 | MEAN | ALL | AUDIT_CYCLE | 865 | 189 | 183 | 493 | 312 | 155 | 17 | 138 | 0.863 |
| C4 | MEAN | ALL | AUDIT_RSI | 865 | 189 | 183 | 493 | 301 | 145 | 14 | 131 | 0.844 |
| C4 | MEAN | ONE | KEEP | 120 | 31 | 31 | 58 | 0 | 0 | 0 | 0 | 0.500 |
| C4 | MEAN | ONE | ALWAYS | 120 | 31 | 31 | 58 | 120 | 31 | 31 | 0 | 0.500 |
| C4 | MEAN | ONE | CROP_PAIR | 120 | 31 | 31 | 58 | 63 | 23 | 7 | 16 | 0.758 |
| C4 | MEAN | ONE | CROP_ENTER | 120 | 31 | 31 | 58 | 94 | 29 | 18 | 11 | 0.677 |
| C4 | MEAN | ONE | CROP_EXIT | 120 | 31 | 31 | 58 | 29 | 17 | 1 | 16 | 0.758 |
| C4 | MEAN | ONE | FRAME_BOX_PAIR | 120 | 31 | 31 | 58 | 55 | 25 | 4 | 21 | 0.839 |
| C4 | MEAN | ONE | FRAME_BOX_ENTER | 120 | 31 | 31 | 58 | 101 | 30 | 19 | 11 | 0.677 |
| C4 | MEAN | ONE | FRAME_BOX_EXIT | 120 | 31 | 31 | 58 | 17 | 9 | 1 | 8 | 0.629 |
| C4 | MEAN | ONE | CLIP_PAIR | 120 | 31 | 31 | 58 | 40 | 21 | 3 | 18 | 0.790 |
| C4 | MEAN | ONE | CLIP_ENTER | 120 | 31 | 31 | 58 | 102 | 31 | 21 | 10 | 0.661 |
| C4 | MEAN | ONE | CLIP_EXIT | 120 | 31 | 31 | 58 | 27 | 17 | 1 | 16 | 0.758 |
| C4 | MEAN | ONE | AUDIT_FRAME | 120 | 31 | 31 | 58 | 55 | 25 | 4 | 21 | 0.839 |
| C4 | MEAN | ONE | AUDIT_CLIP | 120 | 31 | 31 | 58 | 40 | 21 | 3 | 18 | 0.790 |
| C4 | MEAN | ONE | AUDIT_CYCLE | 120 | 31 | 31 | 58 | 46 | 25 | 4 | 21 | 0.839 |
| C4 | MEAN | ONE | AUDIT_RSI | 120 | 31 | 31 | 58 | 48 | 22 | 5 | 17 | 0.774 |
| C4 | PARENT | ALL | KEEP | 905 | 68 | 318 | 519 | 0 | 0 | 0 | 0 | 0.824 |
| C4 | PARENT | ALL | ALWAYS | 905 | 68 | 318 | 519 | 905 | 68 | 318 | -250 | 0.176 |
| C4 | PARENT | ALL | CROP_PAIR | 905 | 68 | 318 | 519 | 297 | 54 | 35 | 19 | 0.873 |
| C4 | PARENT | ALL | CROP_ENTER | 905 | 68 | 318 | 519 | 568 | 64 | 127 | -63 | 0.661 |
| C4 | PARENT | ALL | CROP_EXIT | 905 | 68 | 318 | 519 | 155 | 24 | 4 | 20 | 0.876 |
| C4 | PARENT | ALL | FRAME_BOX_PAIR | 905 | 68 | 318 | 519 | 254 | 55 | 24 | 31 | 0.904 |
| C4 | PARENT | ALL | FRAME_BOX_ENTER | 905 | 68 | 318 | 519 | 601 | 65 | 139 | -74 | 0.632 |
| C4 | PARENT | ALL | FRAME_BOX_EXIT | 905 | 68 | 318 | 519 | 131 | 22 | 6 | 16 | 0.865 |
| C4 | PARENT | ALL | CLIP_PAIR | 905 | 68 | 318 | 519 | 184 | 45 | 20 | 25 | 0.889 |
| C4 | PARENT | ALL | CLIP_ENTER | 905 | 68 | 318 | 519 | 608 | 67 | 143 | -76 | 0.627 |
| C4 | PARENT | ALL | CLIP_EXIT | 905 | 68 | 318 | 519 | 127 | 23 | 1 | 22 | 0.881 |
| C4 | PARENT | ALL | AUDIT_FRAME | 905 | 68 | 318 | 519 | 254 | 55 | 24 | 31 | 0.904 |
| C4 | PARENT | ALL | AUDIT_CLIP | 905 | 68 | 318 | 519 | 184 | 45 | 20 | 25 | 0.889 |
| C4 | PARENT | ALL | AUDIT_CYCLE | 905 | 68 | 318 | 519 | 222 | 50 | 21 | 29 | 0.899 |
| C4 | PARENT | ALL | AUDIT_RSI | 905 | 68 | 318 | 519 | 221 | 48 | 25 | 23 | 0.883 |
| C4 | PARENT | ONE | KEEP | 119 | 16 | 28 | 75 | 0 | 0 | 0 | 0 | 0.636 |
| C4 | PARENT | ONE | ALWAYS | 119 | 16 | 28 | 75 | 119 | 16 | 28 | -12 | 0.364 |
| C4 | PARENT | ONE | CROP_PAIR | 119 | 16 | 28 | 75 | 54 | 10 | 7 | 3 | 0.705 |
| C4 | PARENT | ONE | CROP_ENTER | 119 | 16 | 28 | 75 | 91 | 16 | 20 | -4 | 0.545 |
| C4 | PARENT | ONE | CROP_EXIT | 119 | 16 | 28 | 75 | 26 | 5 | 0 | 5 | 0.750 |
| C4 | PARENT | ONE | FRAME_BOX_PAIR | 119 | 16 | 28 | 75 | 42 | 11 | 3 | 8 | 0.818 |
| C4 | PARENT | ONE | FRAME_BOX_ENTER | 119 | 16 | 28 | 75 | 97 | 16 | 22 | -6 | 0.500 |
| C4 | PARENT | ONE | FRAME_BOX_EXIT | 119 | 16 | 28 | 75 | 22 | 4 | 0 | 4 | 0.727 |
| C4 | PARENT | ONE | CLIP_PAIR | 119 | 16 | 28 | 75 | 38 | 11 | 4 | 7 | 0.795 |
| C4 | PARENT | ONE | CLIP_ENTER | 119 | 16 | 28 | 75 | 100 | 16 | 23 | -7 | 0.477 |
| C4 | PARENT | ONE | CLIP_EXIT | 119 | 16 | 28 | 75 | 21 | 5 | 0 | 5 | 0.750 |
| C4 | PARENT | ONE | AUDIT_FRAME | 119 | 16 | 28 | 75 | 42 | 11 | 3 | 8 | 0.818 |
| C4 | PARENT | ONE | AUDIT_CLIP | 119 | 16 | 28 | 75 | 38 | 11 | 4 | 7 | 0.795 |
| C4 | PARENT | ONE | AUDIT_CYCLE | 119 | 16 | 28 | 75 | 38 | 12 | 3 | 9 | 0.841 |
| C4 | PARENT | ONE | AUDIT_RSI | 119 | 16 | 28 | 75 | 40 | 11 | 4 | 7 | 0.795 |
| C5 | MEAN | ALL | KEEP | 344 | 49 | 53 | 242 | 0 | 0 | 0 | 0 | 0.520 |
| C5 | MEAN | ALL | ALWAYS | 344 | 49 | 53 | 242 | 344 | 49 | 53 | -4 | 0.480 |
| C5 | MEAN | ALL | CROP_PAIR | 344 | 49 | 53 | 242 | 168 | 30 | 20 | 10 | 0.618 |
| C5 | MEAN | ALL | CROP_ENTER | 344 | 49 | 53 | 242 | 120 | 19 | 22 | -3 | 0.490 |
| C5 | MEAN | ALL | CROP_EXIT | 344 | 49 | 53 | 242 | 195 | 25 | 21 | 4 | 0.559 |
| C5 | MEAN | ALL | FRAME_BOX_PAIR | 344 | 49 | 53 | 242 | 172 | 32 | 11 | 21 | 0.725 |
| C5 | MEAN | ALL | FRAME_BOX_ENTER | 344 | 49 | 53 | 242 | 153 | 36 | 30 | 6 | 0.578 |
| C5 | MEAN | ALL | FRAME_BOX_EXIT | 344 | 49 | 53 | 242 | 191 | 24 | 9 | 15 | 0.667 |
| C5 | MEAN | ALL | CLIP_PAIR | 344 | 49 | 53 | 242 | 158 | 28 | 18 | 10 | 0.618 |
| C5 | MEAN | ALL | CLIP_ENTER | 344 | 49 | 53 | 242 | 164 | 31 | 24 | 7 | 0.588 |
| C5 | MEAN | ALL | CLIP_EXIT | 344 | 49 | 53 | 242 | 170 | 21 | 15 | 6 | 0.578 |
| C5 | MEAN | ALL | AUDIT_FRAME | 344 | 49 | 53 | 242 | 172 | 32 | 11 | 21 | 0.725 |
| C5 | MEAN | ALL | AUDIT_CLIP | 344 | 49 | 53 | 242 | 158 | 28 | 18 | 10 | 0.618 |
| C5 | MEAN | ALL | AUDIT_CYCLE | 344 | 49 | 53 | 242 | 155 | 28 | 16 | 12 | 0.637 |
| C5 | MEAN | ALL | AUDIT_RSI | 344 | 49 | 53 | 242 | 151 | 28 | 14 | 14 | 0.657 |
| C5 | MEAN | ONE | KEEP | 26 | 6 | 4 | 16 | 0 | 0 | 0 | 0 | 0.400 |
| C5 | MEAN | ONE | ALWAYS | 26 | 6 | 4 | 16 | 26 | 6 | 4 | 2 | 0.600 |
| C5 | MEAN | ONE | CROP_PAIR | 26 | 6 | 4 | 16 | 12 | 4 | 1 | 3 | 0.700 |
| C5 | MEAN | ONE | CROP_ENTER | 26 | 6 | 4 | 16 | 8 | 1 | 1 | 0 | 0.400 |
| C5 | MEAN | ONE | CROP_EXIT | 26 | 6 | 4 | 16 | 20 | 5 | 2 | 3 | 0.700 |
| C5 | MEAN | ONE | FRAME_BOX_PAIR | 26 | 6 | 4 | 16 | 12 | 4 | 0 | 4 | 0.800 |
| C5 | MEAN | ONE | FRAME_BOX_ENTER | 26 | 6 | 4 | 16 | 14 | 5 | 1 | 4 | 0.800 |
| C5 | MEAN | ONE | FRAME_BOX_EXIT | 26 | 6 | 4 | 16 | 13 | 3 | 1 | 2 | 0.600 |
| C5 | MEAN | ONE | CLIP_PAIR | 26 | 6 | 4 | 16 | 14 | 5 | 1 | 4 | 0.800 |
| C5 | MEAN | ONE | CLIP_ENTER | 26 | 6 | 4 | 16 | 11 | 4 | 0 | 4 | 0.800 |
| C5 | MEAN | ONE | CLIP_EXIT | 26 | 6 | 4 | 16 | 18 | 5 | 2 | 3 | 0.700 |
| C5 | MEAN | ONE | AUDIT_FRAME | 26 | 6 | 4 | 16 | 12 | 4 | 0 | 4 | 0.800 |
| C5 | MEAN | ONE | AUDIT_CLIP | 26 | 6 | 4 | 16 | 14 | 5 | 1 | 4 | 0.800 |
| C5 | MEAN | ONE | AUDIT_CYCLE | 26 | 6 | 4 | 16 | 12 | 4 | 1 | 3 | 0.700 |
| C5 | MEAN | ONE | AUDIT_RSI | 26 | 6 | 4 | 16 | 12 | 4 | 1 | 3 | 0.700 |
| C5 | PARENT | ALL | KEEP | 500 | 39 | 110 | 351 | 0 | 0 | 0 | 0 | 0.738 |
| C5 | PARENT | ALL | ALWAYS | 500 | 39 | 110 | 351 | 500 | 39 | 110 | -71 | 0.262 |
| C5 | PARENT | ALL | CROP_PAIR | 500 | 39 | 110 | 351 | 223 | 21 | 36 | -15 | 0.638 |
| C5 | PARENT | ALL | CROP_ENTER | 500 | 39 | 110 | 351 | 158 | 20 | 41 | -21 | 0.597 |
| C5 | PARENT | ALL | CROP_EXIT | 500 | 39 | 110 | 351 | 299 | 20 | 45 | -25 | 0.570 |
| C5 | PARENT | ALL | FRAME_BOX_PAIR | 500 | 39 | 110 | 351 | 185 | 19 | 21 | -2 | 0.725 |
| C5 | PARENT | ALL | FRAME_BOX_ENTER | 500 | 39 | 110 | 351 | 202 | 25 | 55 | -30 | 0.537 |
| C5 | PARENT | ALL | FRAME_BOX_EXIT | 500 | 39 | 110 | 351 | 243 | 11 | 22 | -11 | 0.664 |
| C5 | PARENT | ALL | CLIP_PAIR | 500 | 39 | 110 | 351 | 219 | 27 | 34 | -7 | 0.691 |
| C5 | PARENT | ALL | CLIP_ENTER | 500 | 39 | 110 | 351 | 219 | 29 | 48 | -19 | 0.611 |
| C5 | PARENT | ALL | CLIP_EXIT | 500 | 39 | 110 | 351 | 250 | 19 | 30 | -11 | 0.664 |
| C5 | PARENT | ALL | AUDIT_FRAME | 500 | 39 | 110 | 351 | 185 | 19 | 21 | -2 | 0.725 |
| C5 | PARENT | ALL | AUDIT_CLIP | 500 | 39 | 110 | 351 | 219 | 27 | 34 | -7 | 0.691 |
| C5 | PARENT | ALL | AUDIT_CYCLE | 500 | 39 | 110 | 351 | 190 | 22 | 25 | -3 | 0.718 |
| C5 | PARENT | ALL | AUDIT_RSI | 500 | 39 | 110 | 351 | 212 | 25 | 27 | -2 | 0.725 |
| C5 | PARENT | ONE | KEEP | 28 | 3 | 9 | 16 | 0 | 0 | 0 | 0 | 0.750 |
| C5 | PARENT | ONE | ALWAYS | 28 | 3 | 9 | 16 | 28 | 3 | 9 | -6 | 0.250 |
| C5 | PARENT | ONE | CROP_PAIR | 28 | 3 | 9 | 16 | 13 | 2 | 3 | -1 | 0.667 |
| C5 | PARENT | ONE | CROP_ENTER | 28 | 3 | 9 | 16 | 9 | 2 | 3 | -1 | 0.667 |
| C5 | PARENT | ONE | CROP_EXIT | 28 | 3 | 9 | 16 | 21 | 2 | 6 | -4 | 0.417 |
| C5 | PARENT | ONE | FRAME_BOX_PAIR | 28 | 3 | 9 | 16 | 12 | 2 | 3 | -1 | 0.667 |
| C5 | PARENT | ONE | FRAME_BOX_ENTER | 28 | 3 | 9 | 16 | 13 | 3 | 4 | -1 | 0.667 |
| C5 | PARENT | ONE | FRAME_BOX_EXIT | 28 | 3 | 9 | 16 | 13 | 2 | 3 | -1 | 0.667 |
| C5 | PARENT | ONE | CLIP_PAIR | 28 | 3 | 9 | 16 | 9 | 2 | 1 | 1 | 0.833 |
| C5 | PARENT | ONE | CLIP_ENTER | 28 | 3 | 9 | 16 | 8 | 3 | 1 | 2 | 0.917 |
| C5 | PARENT | ONE | CLIP_EXIT | 28 | 3 | 9 | 16 | 16 | 2 | 4 | -2 | 0.583 |
| C5 | PARENT | ONE | AUDIT_FRAME | 28 | 3 | 9 | 16 | 12 | 2 | 3 | -1 | 0.667 |
| C5 | PARENT | ONE | AUDIT_CLIP | 28 | 3 | 9 | 16 | 9 | 2 | 1 | 1 | 0.833 |
| C5 | PARENT | ONE | AUDIT_CYCLE | 28 | 3 | 9 | 16 | 13 | 2 | 3 | -1 | 0.667 |
| C5 | PARENT | ONE | AUDIT_RSI | 28 | 3 | 9 | 16 | 15 | 2 | 3 | -1 | 0.667 |
| C6 | MEAN | ALL | KEEP | 96 | 6 | 6 | 84 | 0 | 0 | 0 | 0 | 0.500 |
| C6 | MEAN | ALL | ALWAYS | 96 | 6 | 6 | 84 | 96 | 6 | 6 | 0 | 0.500 |
| C6 | MEAN | ALL | CROP_PAIR | 96 | 6 | 6 | 84 | 53 | 6 | 0 | 6 | 1.000 |
| C6 | MEAN | ALL | CROP_ENTER | 96 | 6 | 6 | 84 | 42 | 5 | 1 | 4 | 0.833 |
| C6 | MEAN | ALL | CROP_EXIT | 96 | 6 | 6 | 84 | 66 | 5 | 0 | 5 | 0.917 |
| C6 | MEAN | ALL | FRAME_BOX_PAIR | 96 | 6 | 6 | 84 | 64 | 6 | 0 | 6 | 1.000 |
| C6 | MEAN | ALL | FRAME_BOX_ENTER | 96 | 6 | 6 | 84 | 34 | 2 | 0 | 2 | 0.667 |
| C6 | MEAN | ALL | FRAME_BOX_EXIT | 96 | 6 | 6 | 84 | 72 | 6 | 1 | 5 | 0.917 |
| C6 | MEAN | ALL | CLIP_PAIR | 96 | 6 | 6 | 84 | 51 | 6 | 0 | 6 | 1.000 |
| C6 | MEAN | ALL | CLIP_ENTER | 96 | 6 | 6 | 84 | 56 | 6 | 1 | 5 | 0.917 |
| C6 | MEAN | ALL | CLIP_EXIT | 96 | 6 | 6 | 84 | 52 | 5 | 0 | 5 | 0.917 |
| C6 | MEAN | ALL | AUDIT_FRAME | 96 | 6 | 6 | 84 | 64 | 6 | 0 | 6 | 1.000 |
| C6 | MEAN | ALL | AUDIT_CLIP | 96 | 6 | 6 | 84 | 51 | 6 | 0 | 6 | 1.000 |
| C6 | MEAN | ALL | AUDIT_CYCLE | 96 | 6 | 6 | 84 | 58 | 6 | 0 | 6 | 1.000 |
| C6 | MEAN | ALL | AUDIT_RSI | 96 | 6 | 6 | 84 | 54 | 6 | 0 | 6 | 1.000 |
| C6 | MEAN | ONE | KEEP | 35 | 6 | 3 | 26 | 0 | 0 | 0 | 0 | 0.333 |
| C6 | MEAN | ONE | ALWAYS | 35 | 6 | 3 | 26 | 35 | 6 | 3 | 3 | 0.667 |
| C6 | MEAN | ONE | CROP_PAIR | 35 | 6 | 3 | 26 | 19 | 6 | 0 | 6 | 1.000 |
| C6 | MEAN | ONE | CROP_ENTER | 35 | 6 | 3 | 26 | 17 | 5 | 1 | 4 | 0.778 |
| C6 | MEAN | ONE | CROP_EXIT | 35 | 6 | 3 | 26 | 19 | 5 | 0 | 5 | 0.889 |
| C6 | MEAN | ONE | FRAME_BOX_PAIR | 35 | 6 | 3 | 26 | 22 | 6 | 0 | 6 | 1.000 |
| C6 | MEAN | ONE | FRAME_BOX_ENTER | 35 | 6 | 3 | 26 | 8 | 2 | 0 | 2 | 0.556 |
| C6 | MEAN | ONE | FRAME_BOX_EXIT | 35 | 6 | 3 | 26 | 25 | 6 | 0 | 6 | 1.000 |
| C6 | MEAN | ONE | CLIP_PAIR | 35 | 6 | 3 | 26 | 20 | 6 | 0 | 6 | 1.000 |
| C6 | MEAN | ONE | CLIP_ENTER | 35 | 6 | 3 | 26 | 22 | 6 | 0 | 6 | 1.000 |
| C6 | MEAN | ONE | CLIP_EXIT | 35 | 6 | 3 | 26 | 15 | 5 | 0 | 5 | 0.889 |
| C6 | MEAN | ONE | AUDIT_FRAME | 35 | 6 | 3 | 26 | 22 | 6 | 0 | 6 | 1.000 |
| C6 | MEAN | ONE | AUDIT_CLIP | 35 | 6 | 3 | 26 | 20 | 6 | 0 | 6 | 1.000 |
| C6 | MEAN | ONE | AUDIT_CYCLE | 35 | 6 | 3 | 26 | 21 | 6 | 0 | 6 | 1.000 |
| C6 | MEAN | ONE | AUDIT_RSI | 35 | 6 | 3 | 26 | 21 | 6 | 0 | 6 | 1.000 |
| C6 | PARENT | ALL | KEEP | 143 | 7 | 14 | 122 | 0 | 0 | 0 | 0 | 0.667 |
| C6 | PARENT | ALL | ALWAYS | 143 | 7 | 14 | 122 | 143 | 7 | 14 | -7 | 0.333 |
| C6 | PARENT | ALL | CROP_PAIR | 143 | 7 | 14 | 122 | 51 | 4 | 1 | 3 | 0.810 |
| C6 | PARENT | ALL | CROP_ENTER | 143 | 7 | 14 | 122 | 43 | 7 | 4 | 3 | 0.810 |
| C6 | PARENT | ALL | CROP_EXIT | 143 | 7 | 14 | 122 | 81 | 3 | 0 | 3 | 0.810 |
| C6 | PARENT | ALL | FRAME_BOX_PAIR | 143 | 7 | 14 | 122 | 56 | 5 | 1 | 4 | 0.857 |
| C6 | PARENT | ALL | FRAME_BOX_ENTER | 143 | 7 | 14 | 122 | 46 | 6 | 3 | 3 | 0.810 |
| C6 | PARENT | ALL | FRAME_BOX_EXIT | 143 | 7 | 14 | 122 | 85 | 4 | 4 | 0 | 0.667 |
| C6 | PARENT | ALL | CLIP_PAIR | 143 | 7 | 14 | 122 | 56 | 3 | 0 | 3 | 0.810 |
| C6 | PARENT | ALL | CLIP_ENTER | 143 | 7 | 14 | 122 | 65 | 6 | 6 | 0 | 0.667 |
| C6 | PARENT | ALL | CLIP_EXIT | 143 | 7 | 14 | 122 | 67 | 2 | 0 | 2 | 0.762 |
| C6 | PARENT | ALL | AUDIT_FRAME | 143 | 7 | 14 | 122 | 56 | 5 | 1 | 4 | 0.857 |
| C6 | PARENT | ALL | AUDIT_CLIP | 143 | 7 | 14 | 122 | 56 | 3 | 0 | 3 | 0.810 |
| C6 | PARENT | ALL | AUDIT_CYCLE | 143 | 7 | 14 | 122 | 55 | 3 | 1 | 2 | 0.762 |
| C6 | PARENT | ALL | AUDIT_RSI | 143 | 7 | 14 | 122 | 54 | 4 | 0 | 4 | 0.857 |
| C6 | PARENT | ONE | KEEP | 38 | 3 | 4 | 31 | 0 | 0 | 0 | 0 | 0.571 |
| C6 | PARENT | ONE | ALWAYS | 38 | 3 | 4 | 31 | 38 | 3 | 4 | -1 | 0.429 |
| C6 | PARENT | ONE | CROP_PAIR | 38 | 3 | 4 | 31 | 13 | 3 | 1 | 2 | 0.857 |
| C6 | PARENT | ONE | CROP_ENTER | 38 | 3 | 4 | 31 | 13 | 3 | 1 | 2 | 0.857 |
| C6 | PARENT | ONE | CROP_EXIT | 38 | 3 | 4 | 31 | 18 | 2 | 0 | 2 | 0.857 |
| C6 | PARENT | ONE | FRAME_BOX_PAIR | 38 | 3 | 4 | 31 | 14 | 3 | 1 | 2 | 0.857 |
| C6 | PARENT | ONE | FRAME_BOX_ENTER | 38 | 3 | 4 | 31 | 12 | 2 | 1 | 1 | 0.714 |
| C6 | PARENT | ONE | FRAME_BOX_EXIT | 38 | 3 | 4 | 31 | 22 | 3 | 2 | 1 | 0.714 |
| C6 | PARENT | ONE | CLIP_PAIR | 38 | 3 | 4 | 31 | 14 | 2 | 0 | 2 | 0.857 |
| C6 | PARENT | ONE | CLIP_ENTER | 38 | 3 | 4 | 31 | 24 | 2 | 3 | -1 | 0.429 |
| C6 | PARENT | ONE | CLIP_EXIT | 38 | 3 | 4 | 31 | 13 | 2 | 0 | 2 | 0.857 |
| C6 | PARENT | ONE | AUDIT_FRAME | 38 | 3 | 4 | 31 | 14 | 3 | 1 | 2 | 0.857 |
| C6 | PARENT | ONE | AUDIT_CLIP | 38 | 3 | 4 | 31 | 14 | 2 | 0 | 2 | 0.857 |
| C6 | PARENT | ONE | AUDIT_CYCLE | 38 | 3 | 4 | 31 | 16 | 2 | 1 | 1 | 0.714 |
| C6 | PARENT | ONE | AUDIT_RSI | 38 | 3 | 4 | 31 | 13 | 2 | 0 | 2 | 0.857 |

## 复核成本

| 方向 | 起点 | 范围 | 决策 | 逻辑问数 | 独立原始键 | 视觉 token | 按原批次分摊秒 | 审计对 | 独立审计对 | 选 CLIP 对数 |
|---|---|---|---|---|---|---|---|---|---|---|
| C1 | MEAN | ALL | KEEP | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C1 | MEAN | ALL | ALWAYS | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C1 | MEAN | ALL | CROP_PAIR | 252 | 252 | 25200 | 3.900 | 0 | 0 | 0 |
| C1 | MEAN | ALL | CROP_ENTER | 126 | 126 | 12600 | 1.970 | 0 | 0 | 0 |
| C1 | MEAN | ALL | CROP_EXIT | 126 | 126 | 12600 | 1.931 | 0 | 0 | 0 |
| C1 | MEAN | ALL | FRAME_BOX_PAIR | 252 | 252 | 145152 | 16.248 | 0 | 0 | 0 |
| C1 | MEAN | ALL | FRAME_BOX_ENTER | 126 | 126 | 72576 | 8.145 | 0 | 0 | 0 |
| C1 | MEAN | ALL | FRAME_BOX_EXIT | 126 | 126 | 72576 | 8.103 | 0 | 0 | 0 |
| C1 | MEAN | ALL | CLIP_PAIR | 252 | 252 | 97000 | 12.461 | 0 | 0 | 126 |
| C1 | MEAN | ALL | CLIP_ENTER | 126 | 126 | 47200 | 6.096 | 0 | 0 | 126 |
| C1 | MEAN | ALL | CLIP_EXIT | 126 | 126 | 49800 | 6.364 | 0 | 0 | 126 |
| C1 | MEAN | ALL | AUDIT_FRAME | 404 | 404 | 183152 | 21.303 | 38 | 38 | 0 |
| C1 | MEAN | ALL | AUDIT_CLIP | 404 | 404 | 148376 | 18.538 | 38 | 38 | 126 |
| C1 | MEAN | ALL | AUDIT_CYCLE | 404 | 404 | 157672 | 19.244 | 38 | 38 | 65 |
| C1 | MEAN | ALL | AUDIT_RSI | 404 | 404 | 165904 | 20.035 | 38 | 38 | 61 |
| C1 | MEAN | ONE | KEEP | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C1 | MEAN | ONE | ALWAYS | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C1 | MEAN | ONE | CROP_PAIR | 58 | 58 | 5800 | 0.896 | 0 | 0 | 0 |
| C1 | MEAN | ONE | CROP_ENTER | 29 | 29 | 2900 | 0.441 | 0 | 0 | 0 |
| C1 | MEAN | ONE | CROP_EXIT | 29 | 29 | 2900 | 0.455 | 0 | 0 | 0 |
| C1 | MEAN | ONE | FRAME_BOX_PAIR | 58 | 58 | 33408 | 3.729 | 0 | 0 | 0 |
| C1 | MEAN | ONE | FRAME_BOX_ENTER | 29 | 29 | 16704 | 1.857 | 0 | 0 | 0 |
| C1 | MEAN | ONE | FRAME_BOX_EXIT | 29 | 29 | 16704 | 1.872 | 0 | 0 | 0 |
| C1 | MEAN | ONE | CLIP_PAIR | 58 | 58 | 22200 | 2.843 | 0 | 0 | 29 |
| C1 | MEAN | ONE | CLIP_ENTER | 29 | 29 | 10900 | 1.382 | 0 | 0 | 29 |
| C1 | MEAN | ONE | CLIP_EXIT | 29 | 29 | 11300 | 1.461 | 0 | 0 | 29 |
| C1 | MEAN | ONE | AUDIT_FRAME | 98 | 98 | 43408 | 5.057 | 10 | 10 | 0 |
| C1 | MEAN | ONE | AUDIT_CLIP | 98 | 98 | 35720 | 4.422 | 10 | 10 | 29 |
| C1 | MEAN | ONE | AUDIT_CYCLE | 98 | 98 | 38332 | 4.644 | 10 | 10 | 13 |
| C1 | MEAN | ONE | AUDIT_RSI | 98 | 98 | 40040 | 4.787 | 10 | 10 | 12 |
| C1 | PARENT | ALL | KEEP | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C1 | PARENT | ALL | ALWAYS | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C1 | PARENT | ALL | CROP_PAIR | 314 | 314 | 31400 | 4.843 | 0 | 0 | 0 |
| C1 | PARENT | ALL | CROP_ENTER | 157 | 157 | 15700 | 2.416 | 0 | 0 | 0 |
| C1 | PARENT | ALL | CROP_EXIT | 157 | 157 | 15700 | 2.427 | 0 | 0 | 0 |
| C1 | PARENT | ALL | FRAME_BOX_PAIR | 314 | 314 | 180864 | 20.306 | 0 | 0 | 0 |
| C1 | PARENT | ALL | FRAME_BOX_ENTER | 157 | 157 | 90432 | 10.163 | 0 | 0 | 0 |
| C1 | PARENT | ALL | FRAME_BOX_EXIT | 157 | 157 | 90432 | 10.143 | 0 | 0 | 0 |
| C1 | PARENT | ALL | CLIP_PAIR | 314 | 314 | 120900 | 15.507 | 0 | 0 | 157 |
| C1 | PARENT | ALL | CLIP_ENTER | 157 | 157 | 59400 | 7.637 | 0 | 0 | 157 |
| C1 | PARENT | ALL | CLIP_EXIT | 157 | 157 | 61500 | 7.870 | 0 | 0 | 157 |
| C1 | PARENT | ALL | AUDIT_FRAME | 490 | 490 | 224864 | 26.113 | 44 | 44 | 0 |
| C1 | PARENT | ALL | AUDIT_CLIP | 490 | 490 | 180388 | 22.539 | 44 | 44 | 157 |
| C1 | PARENT | ALL | AUDIT_CYCLE | 490 | 490 | 194204 | 23.635 | 44 | 44 | 80 |
| C1 | PARENT | ALL | AUDIT_RSI | 490 | 490 | 205152 | 24.654 | 44 | 44 | 69 |
| C1 | PARENT | ONE | KEEP | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C1 | PARENT | ONE | ALWAYS | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C1 | PARENT | ONE | CROP_PAIR | 58 | 58 | 5800 | 0.880 | 0 | 0 | 0 |
| C1 | PARENT | ONE | CROP_ENTER | 29 | 29 | 2900 | 0.440 | 0 | 0 | 0 |
| C1 | PARENT | ONE | CROP_EXIT | 29 | 29 | 2900 | 0.440 | 0 | 0 | 0 |
| C1 | PARENT | ONE | FRAME_BOX_PAIR | 58 | 58 | 33408 | 3.746 | 0 | 0 | 0 |
| C1 | PARENT | ONE | FRAME_BOX_ENTER | 29 | 29 | 16704 | 1.863 | 0 | 0 | 0 |
| C1 | PARENT | ONE | FRAME_BOX_EXIT | 29 | 29 | 16704 | 1.884 | 0 | 0 | 0 |
| C1 | PARENT | ONE | CLIP_PAIR | 58 | 58 | 22500 | 2.871 | 0 | 0 | 29 |
| C1 | PARENT | ONE | CLIP_ENTER | 29 | 29 | 10900 | 1.380 | 0 | 0 | 29 |
| C1 | PARENT | ONE | CLIP_EXIT | 29 | 29 | 11600 | 1.491 | 0 | 0 | 29 |
| C1 | PARENT | ONE | AUDIT_FRAME | 98 | 98 | 43408 | 5.070 | 10 | 10 | 0 |
| C1 | PARENT | ONE | AUDIT_CLIP | 98 | 98 | 36020 | 4.480 | 10 | 10 | 29 |
| C1 | PARENT | ONE | AUDIT_CYCLE | 98 | 98 | 38332 | 4.652 | 10 | 10 | 13 |
| C1 | PARENT | ONE | AUDIT_RSI | 98 | 98 | 39540 | 4.747 | 10 | 10 | 12 |
| C2 | MEAN | ALL | KEEP | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C2 | MEAN | ALL | ALWAYS | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C2 | MEAN | ALL | CROP_PAIR | 1290 | 1290 | 129000 | 63.399 | 0 | 0 | 0 |
| C2 | MEAN | ALL | CROP_ENTER | 645 | 645 | 64500 | 31.737 | 0 | 0 | 0 |
| C2 | MEAN | ALL | CROP_EXIT | 645 | 645 | 64500 | 31.662 | 0 | 0 | 0 |
| C2 | MEAN | ALL | FRAME_BOX_PAIR | 1290 | 1290 | 412800 | 118.482 | 0 | 0 | 0 |
| C2 | MEAN | ALL | FRAME_BOX_ENTER | 645 | 645 | 206400 | 59.200 | 0 | 0 | 0 |
| C2 | MEAN | ALL | FRAME_BOX_EXIT | 645 | 645 | 206400 | 59.281 | 0 | 0 | 0 |
| C2 | MEAN | ALL | CLIP_PAIR | 1290 | 1290 | 464500 | 162.794 | 0 | 0 | 645 |
| C2 | MEAN | ALL | CLIP_ENTER | 645 | 645 | 228900 | 82.895 | 0 | 0 | 645 |
| C2 | MEAN | ALL | CLIP_EXIT | 645 | 645 | 235600 | 79.900 | 0 | 0 | 645 |
| C2 | MEAN | ALL | AUDIT_FRAME | 1870 | 1860 | 548000 | 166.958 | 145 | 135 | 0 |
| C2 | MEAN | ALL | AUDIT_CLIP | 1870 | 1860 | 585300 | 199.264 | 145 | 135 | 645 |
| C2 | MEAN | ALL | AUDIT_CYCLE | 1870 | 1860 | 571660 | 189.556 | 145 | 135 | 331 |
| C2 | MEAN | ALL | AUDIT_RSI | 1870 | 1860 | 576580 | 188.535 | 145 | 135 | 310 |
| C2 | MEAN | ONE | KEEP | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C2 | MEAN | ONE | ALWAYS | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C2 | MEAN | ONE | CROP_PAIR | 54 | 54 | 5400 | 2.107 | 0 | 0 | 0 |
| C2 | MEAN | ONE | CROP_ENTER | 27 | 27 | 2700 | 1.043 | 0 | 0 | 0 |
| C2 | MEAN | ONE | CROP_EXIT | 27 | 27 | 2700 | 1.064 | 0 | 0 | 0 |
| C2 | MEAN | ONE | FRAME_BOX_PAIR | 54 | 54 | 17280 | 3.900 | 0 | 0 | 0 |
| C2 | MEAN | ONE | FRAME_BOX_ENTER | 27 | 27 | 8640 | 1.961 | 0 | 0 | 0 |
| C2 | MEAN | ONE | FRAME_BOX_EXIT | 27 | 27 | 8640 | 1.939 | 0 | 0 | 0 |
| C2 | MEAN | ONE | CLIP_PAIR | 54 | 54 | 19200 | 5.314 | 0 | 0 | 27 |
| C2 | MEAN | ONE | CLIP_ENTER | 27 | 27 | 9900 | 2.821 | 0 | 0 | 27 |
| C2 | MEAN | ONE | CLIP_EXIT | 27 | 27 | 9300 | 2.493 | 0 | 0 | 27 |
| C2 | MEAN | ONE | AUDIT_FRAME | 86 | 85 | 24480 | 5.699 | 8 | 7 | 0 |
| C2 | MEAN | ONE | AUDIT_CLIP | 86 | 85 | 25820 | 6.725 | 8 | 7 | 27 |
| C2 | MEAN | ONE | AUDIT_CYCLE | 86 | 85 | 25060 | 6.157 | 8 | 7 | 13 |
| C2 | MEAN | ONE | AUDIT_RSI | 86 | 85 | 25880 | 5.949 | 8 | 7 | 12 |
| C2 | PARENT | ALL | KEEP | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C2 | PARENT | ALL | ALWAYS | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C2 | PARENT | ALL | CROP_PAIR | 1442 | 1442 | 144200 | 69.607 | 0 | 0 | 0 |
| C2 | PARENT | ALL | CROP_ENTER | 721 | 721 | 72100 | 34.802 | 0 | 0 | 0 |
| C2 | PARENT | ALL | CROP_EXIT | 721 | 721 | 72100 | 34.805 | 0 | 0 | 0 |
| C2 | PARENT | ALL | FRAME_BOX_PAIR | 1442 | 1442 | 461440 | 132.768 | 0 | 0 | 0 |
| C2 | PARENT | ALL | FRAME_BOX_ENTER | 721 | 721 | 230720 | 66.339 | 0 | 0 | 0 |
| C2 | PARENT | ALL | FRAME_BOX_EXIT | 721 | 721 | 230720 | 66.429 | 0 | 0 | 0 |
| C2 | PARENT | ALL | CLIP_PAIR | 1442 | 1442 | 515800 | 179.215 | 0 | 0 | 721 |
| C2 | PARENT | ALL | CLIP_ENTER | 721 | 721 | 257600 | 90.980 | 0 | 0 | 721 |
| C2 | PARENT | ALL | CLIP_EXIT | 721 | 721 | 258200 | 88.235 | 0 | 0 | 721 |
| C2 | PARENT | ALL | AUDIT_FRAME | 2094 | 2085 | 615640 | 185.893 | 163 | 154 | 0 |
| C2 | PARENT | ALL | AUDIT_CLIP | 2094 | 2085 | 651820 | 218.869 | 163 | 154 | 721 |
| C2 | PARENT | ALL | AUDIT_CYCLE | 2094 | 2085 | 641340 | 208.499 | 163 | 154 | 385 |
| C2 | PARENT | ALL | AUDIT_RSI | 2094 | 2085 | 616080 | 202.648 | 163 | 154 | 129 |
| C2 | PARENT | ONE | KEEP | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C2 | PARENT | ONE | ALWAYS | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C2 | PARENT | ONE | CROP_PAIR | 54 | 54 | 5400 | 2.126 | 0 | 0 | 0 |
| C2 | PARENT | ONE | CROP_ENTER | 27 | 27 | 2700 | 1.062 | 0 | 0 | 0 |
| C2 | PARENT | ONE | CROP_EXIT | 27 | 27 | 2700 | 1.063 | 0 | 0 | 0 |
| C2 | PARENT | ONE | FRAME_BOX_PAIR | 54 | 54 | 17280 | 3.880 | 0 | 0 | 0 |
| C2 | PARENT | ONE | FRAME_BOX_ENTER | 27 | 27 | 8640 | 1.953 | 0 | 0 | 0 |
| C2 | PARENT | ONE | FRAME_BOX_EXIT | 27 | 27 | 8640 | 1.926 | 0 | 0 | 0 |
| C2 | PARENT | ONE | CLIP_PAIR | 54 | 54 | 19300 | 5.627 | 0 | 0 | 27 |
| C2 | PARENT | ONE | CLIP_ENTER | 27 | 27 | 9700 | 2.909 | 0 | 0 | 27 |
| C2 | PARENT | ONE | CLIP_EXIT | 27 | 27 | 9600 | 2.717 | 0 | 0 | 27 |
| C2 | PARENT | ONE | AUDIT_FRAME | 86 | 86 | 24680 | 5.719 | 8 | 8 | 0 |
| C2 | PARENT | ONE | AUDIT_CLIP | 86 | 86 | 26020 | 7.064 | 8 | 8 | 27 |
| C2 | PARENT | ONE | AUDIT_CYCLE | 86 | 86 | 25160 | 6.443 | 8 | 8 | 13 |
| C2 | PARENT | ONE | AUDIT_RSI | 86 | 86 | 25560 | 6.303 | 8 | 8 | 9 |
| C3 | MEAN | ALL | KEEP | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C3 | MEAN | ALL | ALWAYS | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C3 | MEAN | ALL | CROP_PAIR | 1288 | 1288 | 128800 | 40.956 | 0 | 0 | 0 |
| C3 | MEAN | ALL | CROP_ENTER | 644 | 644 | 64400 | 20.453 | 0 | 0 | 0 |
| C3 | MEAN | ALL | CROP_EXIT | 644 | 644 | 64400 | 20.503 | 0 | 0 | 0 |
| C3 | MEAN | ALL | FRAME_BOX_PAIR | 1288 | 1288 | 741888 | 110.348 | 0 | 0 | 0 |
| C3 | MEAN | ALL | FRAME_BOX_ENTER | 644 | 644 | 370944 | 55.097 | 0 | 0 | 0 |
| C3 | MEAN | ALL | FRAME_BOX_EXIT | 644 | 644 | 370944 | 55.251 | 0 | 0 | 0 |
| C3 | MEAN | ALL | CLIP_PAIR | 1288 | 1288 | 501400 | 105.075 | 0 | 0 | 644 |
| C3 | MEAN | ALL | CLIP_ENTER | 644 | 644 | 249400 | 52.755 | 0 | 0 | 644 |
| C3 | MEAN | ALL | CLIP_EXIT | 644 | 644 | 252000 | 52.320 | 0 | 0 | 644 |
| C3 | MEAN | ALL | AUDIT_FRAME | 1836 | 1829 | 873788 | 145.592 | 137 | 130 | 0 |
| C3 | MEAN | ALL | AUDIT_CLIP | 1836 | 1829 | 685924 | 140.428 | 137 | 130 | 644 |
| C3 | MEAN | ALL | AUDIT_CYCLE | 1836 | 1829 | 758516 | 142.316 | 137 | 130 | 311 |
| C3 | MEAN | ALL | AUDIT_RSI | 1836 | 1829 | 751116 | 139.309 | 137 | 130 | 388 |
| C3 | MEAN | ONE | KEEP | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C3 | MEAN | ONE | ALWAYS | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C3 | MEAN | ONE | CROP_PAIR | 232 | 232 | 23200 | 8.802 | 0 | 0 | 0 |
| C3 | MEAN | ONE | CROP_ENTER | 116 | 116 | 11600 | 4.337 | 0 | 0 | 0 |
| C3 | MEAN | ONE | CROP_EXIT | 116 | 116 | 11600 | 4.464 | 0 | 0 | 0 |
| C3 | MEAN | ONE | FRAME_BOX_PAIR | 232 | 232 | 133632 | 22.111 | 0 | 0 | 0 |
| C3 | MEAN | ONE | FRAME_BOX_ENTER | 116 | 116 | 66816 | 11.022 | 0 | 0 | 0 |
| C3 | MEAN | ONE | FRAME_BOX_EXIT | 116 | 116 | 66816 | 11.089 | 0 | 0 | 0 |
| C3 | MEAN | ONE | CLIP_PAIR | 232 | 232 | 89000 | 22.111 | 0 | 0 | 116 |
| C3 | MEAN | ONE | CLIP_ENTER | 116 | 116 | 44500 | 11.354 | 0 | 0 | 116 |
| C3 | MEAN | ONE | CLIP_EXIT | 116 | 116 | 44500 | 10.757 | 0 | 0 | 116 |
| C3 | MEAN | ONE | AUDIT_FRAME | 352 | 349 | 161632 | 30.455 | 30 | 27 | 0 |
| C3 | MEAN | ONE | AUDIT_CLIP | 352 | 349 | 129260 | 30.496 | 30 | 27 | 116 |
| C3 | MEAN | ONE | AUDIT_CYCLE | 352 | 349 | 140620 | 30.623 | 30 | 27 | 56 |
| C3 | MEAN | ONE | AUDIT_RSI | 352 | 349 | 146300 | 29.937 | 30 | 27 | 48 |
| C3 | PARENT | ALL | KEEP | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C3 | PARENT | ALL | ALWAYS | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C3 | PARENT | ALL | CROP_PAIR | 1516 | 1516 | 151600 | 48.798 | 0 | 0 | 0 |
| C3 | PARENT | ALL | CROP_ENTER | 758 | 758 | 75800 | 24.337 | 0 | 0 | 0 |
| C3 | PARENT | ALL | CROP_EXIT | 758 | 758 | 75800 | 24.461 | 0 | 0 | 0 |
| C3 | PARENT | ALL | FRAME_BOX_PAIR | 1516 | 1516 | 873216 | 130.538 | 0 | 0 | 0 |
| C3 | PARENT | ALL | FRAME_BOX_ENTER | 758 | 758 | 436608 | 65.244 | 0 | 0 | 0 |
| C3 | PARENT | ALL | FRAME_BOX_EXIT | 758 | 758 | 436608 | 65.294 | 0 | 0 | 0 |
| C3 | PARENT | ALL | CLIP_PAIR | 1516 | 1516 | 590000 | 124.671 | 0 | 0 | 758 |
| C3 | PARENT | ALL | CLIP_ENTER | 758 | 758 | 294600 | 62.654 | 0 | 0 | 758 |
| C3 | PARENT | ALL | CLIP_EXIT | 758 | 758 | 295400 | 62.017 | 0 | 0 | 758 |
| C3 | PARENT | ALL | AUDIT_FRAME | 2220 | 2210 | 1042116 | 168.403 | 176 | 167 | 0 |
| C3 | PARENT | ALL | AUDIT_CLIP | 2220 | 2210 | 826952 | 164.676 | 176 | 167 | 758 |
| C3 | PARENT | ALL | AUDIT_CYCLE | 2220 | 2210 | 900952 | 165.634 | 176 | 167 | 382 |
| C3 | PARENT | ALL | AUDIT_RSI | 2220 | 2210 | 944032 | 164.050 | 176 | 167 | 316 |
| C3 | PARENT | ONE | KEEP | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C3 | PARENT | ONE | ALWAYS | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C3 | PARENT | ONE | CROP_PAIR | 236 | 236 | 23600 | 8.952 | 0 | 0 | 0 |
| C3 | PARENT | ONE | CROP_ENTER | 118 | 118 | 11800 | 4.475 | 0 | 0 | 0 |
| C3 | PARENT | ONE | CROP_EXIT | 118 | 118 | 11800 | 4.476 | 0 | 0 | 0 |
| C3 | PARENT | ONE | FRAME_BOX_PAIR | 236 | 236 | 135936 | 22.643 | 0 | 0 | 0 |
| C3 | PARENT | ONE | FRAME_BOX_ENTER | 118 | 118 | 67968 | 11.320 | 0 | 0 | 0 |
| C3 | PARENT | ONE | FRAME_BOX_EXIT | 118 | 118 | 67968 | 11.324 | 0 | 0 | 0 |
| C3 | PARENT | ONE | CLIP_PAIR | 236 | 236 | 92000 | 22.659 | 0 | 0 | 118 |
| C3 | PARENT | ONE | CLIP_ENTER | 118 | 118 | 45900 | 11.372 | 0 | 0 | 118 |
| C3 | PARENT | ONE | CLIP_EXIT | 118 | 118 | 46100 | 11.287 | 0 | 0 | 118 |
| C3 | PARENT | ONE | AUDIT_FRAME | 356 | 353 | 164436 | 30.500 | 30 | 28 | 0 |
| C3 | PARENT | ONE | AUDIT_CLIP | 356 | 353 | 132260 | 30.644 | 30 | 28 | 118 |
| C3 | PARENT | ONE | AUDIT_CYCLE | 356 | 353 | 143320 | 30.637 | 30 | 28 | 58 |
| C3 | PARENT | ONE | AUDIT_RSI | 356 | 353 | 147796 | 31.239 | 30 | 28 | 53 |
| C4 | MEAN | ALL | KEEP | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C4 | MEAN | ALL | ALWAYS | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C4 | MEAN | ALL | CROP_PAIR | 1730 | 1730 | 173000 | 68.491 | 0 | 0 | 0 |
| C4 | MEAN | ALL | CROP_ENTER | 865 | 865 | 86500 | 34.177 | 0 | 0 | 0 |
| C4 | MEAN | ALL | CROP_EXIT | 865 | 865 | 86500 | 34.314 | 0 | 0 | 0 |
| C4 | MEAN | ALL | FRAME_BOX_PAIR | 1730 | 1730 | 996480 | 168.748 | 0 | 0 | 0 |
| C4 | MEAN | ALL | FRAME_BOX_ENTER | 865 | 865 | 498240 | 84.311 | 0 | 0 | 0 |
| C4 | MEAN | ALL | FRAME_BOX_EXIT | 865 | 865 | 498240 | 84.437 | 0 | 0 | 0 |
| C4 | MEAN | ALL | CLIP_PAIR | 1730 | 1730 | 669700 | 172.188 | 0 | 0 | 865 |
| C4 | MEAN | ALL | CLIP_ENTER | 865 | 865 | 334700 | 85.726 | 0 | 0 | 865 |
| C4 | MEAN | ALL | CLIP_EXIT | 865 | 865 | 335000 | 86.462 | 0 | 0 | 865 |
| C4 | MEAN | ALL | AUDIT_FRAME | 2494 | 2482 | 1179180 | 227.096 | 191 | 179 | 0 |
| C4 | MEAN | ALL | AUDIT_CLIP | 2494 | 2482 | 926732 | 228.873 | 191 | 179 | 865 |
| C4 | MEAN | ALL | AUDIT_CYCLE | 2494 | 2482 | 1013640 | 229.656 | 191 | 179 | 445 |
| C4 | MEAN | ALL | AUDIT_RSI | 2494 | 2482 | 989860 | 227.957 | 191 | 179 | 577 |
| C4 | MEAN | ONE | KEEP | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C4 | MEAN | ONE | ALWAYS | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C4 | MEAN | ONE | CROP_PAIR | 240 | 240 | 24000 | 9.310 | 0 | 0 | 0 |
| C4 | MEAN | ONE | CROP_ENTER | 120 | 120 | 12000 | 4.635 | 0 | 0 | 0 |
| C4 | MEAN | ONE | CROP_EXIT | 120 | 120 | 12000 | 4.675 | 0 | 0 | 0 |
| C4 | MEAN | ONE | FRAME_BOX_PAIR | 240 | 240 | 138240 | 23.326 | 0 | 0 | 0 |
| C4 | MEAN | ONE | FRAME_BOX_ENTER | 120 | 120 | 69120 | 11.632 | 0 | 0 | 0 |
| C4 | MEAN | ONE | FRAME_BOX_EXIT | 120 | 120 | 69120 | 11.695 | 0 | 0 | 0 |
| C4 | MEAN | ONE | CLIP_PAIR | 240 | 240 | 91500 | 24.000 | 0 | 0 | 120 |
| C4 | MEAN | ONE | CLIP_ENTER | 120 | 120 | 46000 | 11.958 | 0 | 0 | 120 |
| C4 | MEAN | ONE | CLIP_EXIT | 120 | 120 | 45500 | 12.043 | 0 | 0 | 120 |
| C4 | MEAN | ONE | AUDIT_FRAME | 360 | 356 | 165540 | 31.748 | 30 | 26 | 0 |
| C4 | MEAN | ONE | AUDIT_CLIP | 360 | 356 | 131660 | 32.524 | 30 | 26 | 120 |
| C4 | MEAN | ONE | AUDIT_CYCLE | 360 | 356 | 143120 | 32.508 | 30 | 26 | 60 |
| C4 | MEAN | ONE | AUDIT_RSI | 360 | 356 | 154880 | 32.628 | 30 | 26 | 33 |
| C4 | PARENT | ALL | KEEP | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C4 | PARENT | ALL | ALWAYS | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C4 | PARENT | ALL | CROP_PAIR | 1810 | 1810 | 181000 | 75.080 | 0 | 0 | 0 |
| C4 | PARENT | ALL | CROP_ENTER | 905 | 905 | 90500 | 37.519 | 0 | 0 | 0 |
| C4 | PARENT | ALL | CROP_EXIT | 905 | 905 | 90500 | 37.562 | 0 | 0 | 0 |
| C4 | PARENT | ALL | FRAME_BOX_PAIR | 1810 | 1810 | 1042560 | 181.172 | 0 | 0 | 0 |
| C4 | PARENT | ALL | FRAME_BOX_ENTER | 905 | 905 | 521280 | 90.554 | 0 | 0 | 0 |
| C4 | PARENT | ALL | FRAME_BOX_EXIT | 905 | 905 | 521280 | 90.619 | 0 | 0 | 0 |
| C4 | PARENT | ALL | CLIP_PAIR | 1810 | 1810 | 699500 | 186.573 | 0 | 0 | 905 |
| C4 | PARENT | ALL | CLIP_ENTER | 905 | 905 | 348200 | 92.806 | 0 | 0 | 905 |
| C4 | PARENT | ALL | CLIP_EXIT | 905 | 905 | 351300 | 93.767 | 0 | 0 | 905 |
| C4 | PARENT | ALL | AUDIT_FRAME | 2586 | 2574 | 1228260 | 241.712 | 194 | 182 | 0 |
| C4 | PARENT | ALL | AUDIT_CLIP | 2586 | 2574 | 960588 | 245.059 | 194 | 182 | 905 |
| C4 | PARENT | ALL | AUDIT_CYCLE | 2586 | 2574 | 1053884 | 244.640 | 194 | 182 | 463 |
| C4 | PARENT | ALL | AUDIT_RSI | 2586 | 2574 | 1071580 | 238.696 | 194 | 182 | 473 |
| C4 | PARENT | ONE | KEEP | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C4 | PARENT | ONE | ALWAYS | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C4 | PARENT | ONE | CROP_PAIR | 238 | 238 | 23800 | 9.303 | 0 | 0 | 0 |
| C4 | PARENT | ONE | CROP_ENTER | 119 | 119 | 11900 | 4.619 | 0 | 0 | 0 |
| C4 | PARENT | ONE | CROP_EXIT | 119 | 119 | 11900 | 4.684 | 0 | 0 | 0 |
| C4 | PARENT | ONE | FRAME_BOX_PAIR | 238 | 238 | 137088 | 23.228 | 0 | 0 | 0 |
| C4 | PARENT | ONE | FRAME_BOX_ENTER | 119 | 119 | 68544 | 11.571 | 0 | 0 | 0 |
| C4 | PARENT | ONE | FRAME_BOX_EXIT | 119 | 119 | 68544 | 11.657 | 0 | 0 | 0 |
| C4 | PARENT | ONE | CLIP_PAIR | 238 | 238 | 90900 | 23.741 | 0 | 0 | 119 |
| C4 | PARENT | ONE | CLIP_ENTER | 119 | 119 | 45600 | 12.065 | 0 | 0 | 119 |
| C4 | PARENT | ONE | CLIP_EXIT | 119 | 119 | 45300 | 11.677 | 0 | 0 | 119 |
| C4 | PARENT | ONE | AUDIT_FRAME | 358 | 355 | 164888 | 31.790 | 30 | 27 | 0 |
| C4 | PARENT | ONE | AUDIT_CLIP | 358 | 355 | 131160 | 32.296 | 30 | 27 | 119 |
| C4 | PARENT | ONE | AUDIT_CYCLE | 358 | 355 | 142220 | 32.204 | 30 | 27 | 59 |
| C4 | PARENT | ONE | AUDIT_RSI | 358 | 355 | 156040 | 31.502 | 30 | 27 | 27 |
| C5 | MEAN | ALL | KEEP | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C5 | MEAN | ALL | ALWAYS | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C5 | MEAN | ALL | CROP_PAIR | 688 | 688 | 68800 | 34.867 | 0 | 0 | 0 |
| C5 | MEAN | ALL | CROP_ENTER | 344 | 344 | 34400 | 17.411 | 0 | 0 | 0 |
| C5 | MEAN | ALL | CROP_EXIT | 344 | 344 | 34400 | 17.456 | 0 | 0 | 0 |
| C5 | MEAN | ALL | FRAME_BOX_PAIR | 688 | 688 | 220160 | 63.527 | 0 | 0 | 0 |
| C5 | MEAN | ALL | FRAME_BOX_ENTER | 344 | 344 | 110080 | 31.699 | 0 | 0 | 0 |
| C5 | MEAN | ALL | FRAME_BOX_EXIT | 344 | 344 | 110080 | 31.828 | 0 | 0 | 0 |
| C5 | MEAN | ALL | CLIP_PAIR | 688 | 688 | 244400 | 88.509 | 0 | 0 | 344 |
| C5 | MEAN | ALL | CLIP_ENTER | 344 | 344 | 123100 | 45.571 | 0 | 0 | 344 |
| C5 | MEAN | ALL | CLIP_EXIT | 344 | 344 | 121300 | 42.938 | 0 | 0 | 344 |
| C5 | MEAN | ALL | AUDIT_FRAME | 1076 | 1063 | 309260 | 95.656 | 97 | 84 | 0 |
| C5 | MEAN | ALL | AUDIT_CLIP | 1076 | 1063 | 324580 | 112.724 | 97 | 84 | 344 |
| C5 | MEAN | ALL | AUDIT_CYCLE | 1076 | 1063 | 324260 | 108.259 | 97 | 84 | 170 |
| C5 | MEAN | ALL | AUDIT_RSI | 1076 | 1063 | 322340 | 112.041 | 97 | 84 | 256 |
| C5 | MEAN | ONE | KEEP | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C5 | MEAN | ONE | ALWAYS | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C5 | MEAN | ONE | CROP_PAIR | 52 | 52 | 5200 | 2.106 | 0 | 0 | 0 |
| C5 | MEAN | ONE | CROP_ENTER | 26 | 26 | 2600 | 1.053 | 0 | 0 | 0 |
| C5 | MEAN | ONE | CROP_EXIT | 26 | 26 | 2600 | 1.054 | 0 | 0 | 0 |
| C5 | MEAN | ONE | FRAME_BOX_PAIR | 52 | 52 | 16640 | 3.826 | 0 | 0 | 0 |
| C5 | MEAN | ONE | FRAME_BOX_ENTER | 26 | 26 | 8320 | 1.919 | 0 | 0 | 0 |
| C5 | MEAN | ONE | FRAME_BOX_EXIT | 26 | 26 | 8320 | 1.908 | 0 | 0 | 0 |
| C5 | MEAN | ONE | CLIP_PAIR | 52 | 52 | 18300 | 4.924 | 0 | 0 | 26 |
| C5 | MEAN | ONE | CLIP_ENTER | 26 | 26 | 9900 | 2.638 | 0 | 0 | 26 |
| C5 | MEAN | ONE | CLIP_EXIT | 26 | 26 | 8400 | 2.286 | 0 | 0 | 26 |
| C5 | MEAN | ONE | AUDIT_FRAME | 84 | 82 | 23440 | 5.593 | 8 | 6 | 0 |
| C5 | MEAN | ONE | AUDIT_CLIP | 84 | 82 | 24820 | 6.340 | 8 | 6 | 26 |
| C5 | MEAN | ONE | AUDIT_CYCLE | 84 | 82 | 24600 | 5.962 | 8 | 6 | 11 |
| C5 | MEAN | ONE | AUDIT_RSI | 84 | 82 | 24340 | 5.772 | 8 | 6 | 12 |
| C5 | PARENT | ALL | KEEP | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C5 | PARENT | ALL | ALWAYS | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C5 | PARENT | ALL | CROP_PAIR | 1000 | 1000 | 100000 | 54.566 | 0 | 0 | 0 |
| C5 | PARENT | ALL | CROP_ENTER | 500 | 500 | 50000 | 27.230 | 0 | 0 | 0 |
| C5 | PARENT | ALL | CROP_EXIT | 500 | 500 | 50000 | 27.336 | 0 | 0 | 0 |
| C5 | PARENT | ALL | FRAME_BOX_PAIR | 1000 | 1000 | 320000 | 96.213 | 0 | 0 | 0 |
| C5 | PARENT | ALL | FRAME_BOX_ENTER | 500 | 500 | 160000 | 48.053 | 0 | 0 | 0 |
| C5 | PARENT | ALL | FRAME_BOX_EXIT | 500 | 500 | 160000 | 48.160 | 0 | 0 | 0 |
| C5 | PARENT | ALL | CLIP_PAIR | 1000 | 1000 | 353600 | 135.272 | 0 | 0 | 500 |
| C5 | PARENT | ALL | CLIP_ENTER | 500 | 500 | 178200 | 67.814 | 0 | 0 | 500 |
| C5 | PARENT | ALL | CLIP_EXIT | 500 | 500 | 175400 | 67.458 | 0 | 0 | 500 |
| C5 | PARENT | ALL | AUDIT_FRAME | 1528 | 1523 | 444000 | 145.071 | 132 | 127 | 0 |
| C5 | PARENT | ALL | AUDIT_CLIP | 1528 | 1523 | 463980 | 171.448 | 132 | 127 | 500 |
| C5 | PARENT | ALL | AUDIT_CYCLE | 1528 | 1523 | 460700 | 163.040 | 132 | 127 | 225 |
| C5 | PARENT | ALL | AUDIT_RSI | 1528 | 1523 | 453200 | 169.386 | 132 | 127 | 340 |
| C5 | PARENT | ONE | KEEP | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C5 | PARENT | ONE | ALWAYS | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C5 | PARENT | ONE | CROP_PAIR | 56 | 56 | 5600 | 2.179 | 0 | 0 | 0 |
| C5 | PARENT | ONE | CROP_ENTER | 28 | 28 | 2800 | 1.095 | 0 | 0 | 0 |
| C5 | PARENT | ONE | CROP_EXIT | 28 | 28 | 2800 | 1.085 | 0 | 0 | 0 |
| C5 | PARENT | ONE | FRAME_BOX_PAIR | 56 | 56 | 17920 | 3.960 | 0 | 0 | 0 |
| C5 | PARENT | ONE | FRAME_BOX_ENTER | 28 | 28 | 8960 | 1.972 | 0 | 0 | 0 |
| C5 | PARENT | ONE | FRAME_BOX_EXIT | 28 | 28 | 8960 | 1.987 | 0 | 0 | 0 |
| C5 | PARENT | ONE | CLIP_PAIR | 56 | 56 | 18900 | 5.238 | 0 | 0 | 28 |
| C5 | PARENT | ONE | CLIP_ENTER | 28 | 28 | 9600 | 2.765 | 0 | 0 | 28 |
| C5 | PARENT | ONE | CLIP_EXIT | 28 | 28 | 9300 | 2.473 | 0 | 0 | 28 |
| C5 | PARENT | ONE | AUDIT_FRAME | 88 | 87 | 24620 | 5.680 | 8 | 7 | 0 |
| C5 | PARENT | ONE | AUDIT_CLIP | 88 | 87 | 25520 | 6.680 | 8 | 7 | 28 |
| C5 | PARENT | ONE | AUDIT_CYCLE | 88 | 87 | 25300 | 6.290 | 8 | 7 | 13 |
| C5 | PARENT | ONE | AUDIT_RSI | 88 | 87 | 25540 | 5.860 | 8 | 7 | 14 |
| C6 | MEAN | ALL | KEEP | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C6 | MEAN | ALL | ALWAYS | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C6 | MEAN | ALL | CROP_PAIR | 192 | 192 | 19200 | 2.968 | 0 | 0 | 0 |
| C6 | MEAN | ALL | CROP_ENTER | 96 | 96 | 9600 | 1.480 | 0 | 0 | 0 |
| C6 | MEAN | ALL | CROP_EXIT | 96 | 96 | 9600 | 1.488 | 0 | 0 | 0 |
| C6 | MEAN | ALL | FRAME_BOX_PAIR | 192 | 192 | 110592 | 12.317 | 0 | 0 | 0 |
| C6 | MEAN | ALL | FRAME_BOX_ENTER | 96 | 96 | 55296 | 6.144 | 0 | 0 | 0 |
| C6 | MEAN | ALL | FRAME_BOX_EXIT | 96 | 96 | 55296 | 6.172 | 0 | 0 | 0 |
| C6 | MEAN | ALL | CLIP_PAIR | 192 | 192 | 73300 | 9.363 | 0 | 0 | 96 |
| C6 | MEAN | ALL | CLIP_ENTER | 96 | 96 | 36700 | 4.695 | 0 | 0 | 96 |
| C6 | MEAN | ALL | CLIP_EXIT | 96 | 96 | 36600 | 4.668 | 0 | 0 | 96 |
| C6 | MEAN | ALL | AUDIT_FRAME | 304 | 303 | 138192 | 15.973 | 28 | 27 | 0 |
| C6 | MEAN | ALL | AUDIT_CLIP | 304 | 303 | 111056 | 13.784 | 28 | 27 | 96 |
| C6 | MEAN | ALL | AUDIT_CYCLE | 304 | 303 | 122208 | 14.740 | 28 | 27 | 42 |
| C6 | MEAN | ALL | AUDIT_RSI | 304 | 303 | 115984 | 14.184 | 28 | 27 | 72 |
| C6 | MEAN | ONE | KEEP | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C6 | MEAN | ONE | ALWAYS | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C6 | MEAN | ONE | CROP_PAIR | 70 | 70 | 7000 | 1.068 | 0 | 0 | 0 |
| C6 | MEAN | ONE | CROP_ENTER | 35 | 35 | 3500 | 0.534 | 0 | 0 | 0 |
| C6 | MEAN | ONE | CROP_EXIT | 35 | 35 | 3500 | 0.534 | 0 | 0 | 0 |
| C6 | MEAN | ONE | FRAME_BOX_PAIR | 70 | 70 | 40320 | 4.473 | 0 | 0 | 0 |
| C6 | MEAN | ONE | FRAME_BOX_ENTER | 35 | 35 | 20160 | 2.231 | 0 | 0 | 0 |
| C6 | MEAN | ONE | FRAME_BOX_EXIT | 35 | 35 | 20160 | 2.242 | 0 | 0 | 0 |
| C6 | MEAN | ONE | CLIP_PAIR | 70 | 70 | 27500 | 3.502 | 0 | 0 | 35 |
| C6 | MEAN | ONE | CLIP_ENTER | 35 | 35 | 14000 | 1.790 | 0 | 0 | 35 |
| C6 | MEAN | ONE | CLIP_EXIT | 35 | 35 | 13500 | 1.713 | 0 | 0 | 35 |
| C6 | MEAN | ONE | AUDIT_FRAME | 110 | 109 | 49920 | 5.739 | 10 | 9 | 0 |
| C6 | MEAN | ONE | AUDIT_CLIP | 110 | 109 | 40920 | 5.070 | 10 | 9 | 35 |
| C6 | MEAN | ONE | AUDIT_CYCLE | 110 | 109 | 43936 | 5.303 | 10 | 9 | 17 |
| C6 | MEAN | ONE | AUDIT_RSI | 110 | 109 | 42328 | 5.173 | 10 | 9 | 25 |
| C6 | PARENT | ALL | KEEP | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C6 | PARENT | ALL | ALWAYS | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C6 | PARENT | ALL | CROP_PAIR | 286 | 286 | 28600 | 4.444 | 0 | 0 | 0 |
| C6 | PARENT | ALL | CROP_ENTER | 143 | 143 | 14300 | 2.215 | 0 | 0 | 0 |
| C6 | PARENT | ALL | CROP_EXIT | 143 | 143 | 14300 | 2.229 | 0 | 0 | 0 |
| C6 | PARENT | ALL | FRAME_BOX_PAIR | 286 | 286 | 164736 | 18.460 | 0 | 0 | 0 |
| C6 | PARENT | ALL | FRAME_BOX_ENTER | 143 | 143 | 82368 | 9.216 | 0 | 0 | 0 |
| C6 | PARENT | ALL | FRAME_BOX_EXIT | 143 | 143 | 82368 | 9.244 | 0 | 0 | 0 |
| C6 | PARENT | ALL | CLIP_PAIR | 286 | 286 | 110600 | 14.114 | 0 | 0 | 143 |
| C6 | PARENT | ALL | CLIP_ENTER | 143 | 143 | 55200 | 7.042 | 0 | 0 | 143 |
| C6 | PARENT | ALL | CLIP_EXIT | 143 | 143 | 55400 | 7.072 | 0 | 0 | 143 |
| C6 | PARENT | ALL | AUDIT_FRAME | 438 | 437 | 202336 | 23.434 | 38 | 37 | 0 |
| C6 | PARENT | ALL | AUDIT_CLIP | 438 | 437 | 161876 | 20.136 | 38 | 37 | 143 |
| C6 | PARENT | ALL | AUDIT_CYCLE | 438 | 437 | 175844 | 21.331 | 38 | 37 | 71 |
| C6 | PARENT | ALL | AUDIT_RSI | 438 | 437 | 177664 | 21.397 | 38 | 37 | 76 |
| C6 | PARENT | ONE | KEEP | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C6 | PARENT | ONE | ALWAYS | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C6 | PARENT | ONE | CROP_PAIR | 76 | 76 | 7600 | 1.165 | 0 | 0 | 0 |
| C6 | PARENT | ONE | CROP_ENTER | 38 | 38 | 3800 | 0.581 | 0 | 0 | 0 |
| C6 | PARENT | ONE | CROP_EXIT | 38 | 38 | 3800 | 0.584 | 0 | 0 | 0 |
| C6 | PARENT | ONE | FRAME_BOX_PAIR | 76 | 76 | 43776 | 4.857 | 0 | 0 | 0 |
| C6 | PARENT | ONE | FRAME_BOX_ENTER | 38 | 38 | 21888 | 2.437 | 0 | 0 | 0 |
| C6 | PARENT | ONE | FRAME_BOX_EXIT | 38 | 38 | 21888 | 2.420 | 0 | 0 | 0 |
| C6 | PARENT | ONE | CLIP_PAIR | 76 | 76 | 29800 | 3.778 | 0 | 0 | 38 |
| C6 | PARENT | ONE | CLIP_ENTER | 38 | 38 | 15200 | 1.915 | 0 | 0 | 38 |
| C6 | PARENT | ONE | CLIP_EXIT | 38 | 38 | 14600 | 1.863 | 0 | 0 | 38 |
| C6 | PARENT | ONE | AUDIT_FRAME | 124 | 123 | 55376 | 6.389 | 12 | 11 | 0 |
| C6 | PARENT | ONE | AUDIT_CLIP | 124 | 123 | 45924 | 5.661 | 12 | 11 | 38 |
| C6 | PARENT | ONE | AUDIT_CYCLE | 124 | 123 | 49092 | 5.896 | 12 | 11 | 17 |
| C6 | PARENT | ONE | AUDIT_RSI | 124 | 123 | 48740 | 5.878 | 12 | 11 | 23 |

计费单位是一句对一个人的一次核查。两人的三视野审计计六问，缺历史的 CLIP 若复用 CROP，独立原始键去重。这里为重放已封存回答；新 GPU 前向为零。ALL 是全集诊断，ONE 的分母是有模板分歧的探针帧，两种范围都不代表全程 25% 时钟。所得值为同人数的匹配增减。区间按原视频聚类，KITTI 四视频只报点估计。全部数据用于开发。

[完整预登记](face_dispute_verification_protocol_20261201.md) · [逐视频数据与区间](face_dispute_verification_20261201.json)
