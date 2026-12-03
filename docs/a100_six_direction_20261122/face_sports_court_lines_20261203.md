# SportsMOT 队伍侧别的场线参照

覆盖 C3/C4 全 90 个方向–视频、932 条方向–表达。门槛 False。逐帧输入及预测先封存，官评复算误差 0.0。固定原付费、候选、框和 ID。

| 方向 | 方案 | HOTA | 差 | DetA | AssA | 行数 | 增真 | 撤真 | 增假 | 撤假 |
|---|---|---|---|---|---|---|---|---|---|---|
| C3 | BASE | 67.903 | 0.000 | 68.336 | 67.492 | 1535021 | 0 | 0 | 0 | 0 |
| C3 | COLOR | 67.904 | 0.001 | 68.338 | 67.492 | 1535041 | 30 | 1 | 5 | 14 |
| C3 | COURT | 67.903 | 0.000 | 68.337 | 67.492 | 1535037 | 18 | 0 | 0 | 2 |
| C3 | COURT_AT_BASE | 67.903 | 0.000 | 68.336 | 67.492 | 1535021 | 0 | 0 | 0 | 0 |
| C3 | IMAGE_AT_COURT | 67.903 | 0.000 | 68.337 | 67.492 | 1535037 | 18 | 0 | 0 | 2 |
| C3 | TRACK_AT_COURT | 67.903 | 0.000 | 68.337 | 67.492 | 1535037 | 19 | 0 | 2 | 5 |
| C4 | BASE | 67.779 | 0.000 | 67.607 | 67.971 | 1436887 | 0 | 0 | 0 | 0 |
| C4 | COLOR | 67.781 | 0.002 | 67.612 | 67.970 | 1436925 | 63 | 1 | 5 | 29 |
| C4 | COURT | 67.780 | 0.001 | 67.611 | 67.969 | 1436920 | 46 | 0 | 0 | 13 |
| C4 | COURT_AT_BASE | 67.779 | 0.000 | 67.608 | 67.971 | 1436887 | 1 | 0 | 8 | 9 |
| C4 | IMAGE_AT_COURT | 67.780 | 0.001 | 67.611 | 67.969 | 1436920 | 46 | 0 | 0 | 13 |
| C4 | TRACK_AT_COURT | 67.780 | 0.001 | 67.611 | 67.969 | 1436920 | 46 | 0 | 4 | 17 |

| 方向 | 方案 | 切面 | HOTA | 差 | TP50 | FP50 |
|---|---|---|---|---|---|---|
| C3 | BASE | libero | 26.695 | 0.000 | 4235 | 24088 |
| C3 | BASE | team_clause | 23.715 | 0.000 | 1153 | 1851 |
| C3 | BASE | bare_team | 69.873 | 0.000 | 48962 | 9588 |
| C3 | BASE | goalkeeper | 7.182 | 0.000 | 231 | 15347 |
| C3 | COLOR | libero | 26.696 | 0.001 | 4235 | 24086 |
| C3 | COLOR | team_clause | 23.715 | 0.000 | 1153 | 1851 |
| C3 | COLOR | bare_team | 69.895 | 0.022 | 48991 | 9581 |
| C3 | COLOR | goalkeeper | 7.182 | 0.000 | 231 | 15347 |
| C3 | COURT | libero | 26.695 | 0.000 | 4235 | 24088 |
| C3 | COURT | team_clause | 23.715 | 0.000 | 1153 | 1851 |
| C3 | COURT | bare_team | 69.879 | 0.006 | 48980 | 9586 |
| C3 | COURT | goalkeeper | 7.182 | 0.000 | 231 | 15347 |
| C3 | COURT_AT_BASE | libero | 26.695 | 0.000 | 4235 | 24088 |
| C3 | COURT_AT_BASE | team_clause | 23.715 | 0.000 | 1153 | 1851 |
| C3 | COURT_AT_BASE | bare_team | 69.873 | 0.000 | 48962 | 9588 |
| C3 | COURT_AT_BASE | goalkeeper | 7.182 | 0.000 | 231 | 15347 |
| C3 | IMAGE_AT_COURT | libero | 26.695 | 0.000 | 4235 | 24088 |
| C3 | IMAGE_AT_COURT | team_clause | 23.715 | 0.000 | 1153 | 1851 |
| C3 | IMAGE_AT_COURT | bare_team | 69.879 | 0.006 | 48980 | 9586 |
| C3 | IMAGE_AT_COURT | goalkeeper | 7.182 | 0.000 | 231 | 15347 |
| C3 | TRACK_AT_COURT | libero | 26.702 | 0.007 | 4236 | 24087 |
| C3 | TRACK_AT_COURT | team_clause | 23.715 | 0.000 | 1153 | 1851 |
| C3 | TRACK_AT_COURT | bare_team | 69.879 | 0.006 | 48980 | 9586 |
| C3 | TRACK_AT_COURT | goalkeeper | 7.182 | 0.000 | 231 | 15347 |
| C4 | BASE | libero | 20.435 | 0.000 | 1432 | 10780 |
| C4 | BASE | team_clause | 3.063 | 0.000 | 109 | 1379 |
| C4 | BASE | bare_team | 68.812 | 0.000 | 47392 | 10198 |
| C4 | BASE | goalkeeper | 8.583 | 0.000 | 121 | 979 |
| C4 | COLOR | libero | 20.444 | 0.008 | 1432 | 10765 |
| C4 | COLOR | team_clause | 3.063 | 0.000 | 109 | 1379 |
| C4 | COLOR | bare_team | 68.846 | 0.034 | 47455 | 10188 |
| C4 | COLOR | goalkeeper | 8.583 | 0.000 | 121 | 979 |
| C4 | COURT | libero | 20.440 | 0.005 | 1432 | 10771 |
| C4 | COURT | team_clause | 3.063 | 0.000 | 109 | 1379 |
| C4 | COURT | bare_team | 68.830 | 0.018 | 47439 | 10193 |
| C4 | COURT | goalkeeper | 8.583 | 0.000 | 121 | 979 |
| C4 | COURT_AT_BASE | libero | 20.442 | 0.007 | 1433 | 10779 |
| C4 | COURT_AT_BASE | team_clause | 3.063 | 0.000 | 109 | 1379 |
| C4 | COURT_AT_BASE | bare_team | 68.812 | 0.000 | 47392 | 10198 |
| C4 | COURT_AT_BASE | goalkeeper | 8.583 | 0.000 | 121 | 979 |
| C4 | IMAGE_AT_COURT | libero | 20.440 | 0.005 | 1432 | 10771 |
| C4 | IMAGE_AT_COURT | team_clause | 3.063 | 0.000 | 109 | 1379 |
| C4 | IMAGE_AT_COURT | bare_team | 68.830 | 0.018 | 47439 | 10193 |
| C4 | IMAGE_AT_COURT | goalkeeper | 8.583 | 0.000 | 121 | 979 |
| C4 | TRACK_AT_COURT | libero | 20.440 | 0.005 | 1432 | 10771 |
| C4 | TRACK_AT_COURT | team_clause | 3.063 | 0.000 | 109 | 1379 |
| C4 | TRACK_AT_COURT | bare_team | 68.830 | 0.018 | 47439 | 10193 |
| C4 | TRACK_AT_COURT | goalkeeper | 8.583 | 0.000 | 121 | 979 |

| 视频 | 读帧 | 颜色支持帧 | 双标记支持帧 | 原图含前缀复验秒 |
|---|---|---|---|---|
| v_0kUtTtmLaJA_c004 | 109 | 1 | 1 | 2.724 |
| v_0kUtTtmLaJA_c005 | 70 | 0 | 0 | 2.111 |
| v_0kUtTtmLaJA_c006 | 70 | 0 | 0 | 2.107 |
| v_0kUtTtmLaJA_c007 | 55 | 0 | 0 | 1.888 |
| v_0kUtTtmLaJA_c008 | 54 | 0 | 0 | 1.864 |
| v_0kUtTtmLaJA_c010 | 55 | 0 | 0 | 1.889 |
| v_4-EmEtrturE_c009 | 51 | 1 | 1 | 0.832 |
| v_9MHDmAMxO5I_c002 | 48 | 0 | 0 | 0.807 |
| v_9MHDmAMxO5I_c003 | 46 | 0 | 0 | 0.743 |
| v_9MHDmAMxO5I_c004 | 92 | 0 | 0 | 1.510 |
| v_9MHDmAMxO5I_c006 | 54 | 1 | 0 | 0.874 |
| v_9MHDmAMxO5I_c009 | 102 | 1 | 0 | 1.629 |
| v_cC2mHWqMcjk_c007 | 137 | 9 | 9 | 1.968 |
| v_cC2mHWqMcjk_c008 | 52 | 1 | 1 | 0.729 |
| v_cC2mHWqMcjk_c009 | 86 | 1 | 1 | 1.259 |

感知封存累计墙钟 4.06 秒。新增训练、教师、GPU、生成 GT 打开均为 0。其余视频和角色保留原名单。机器文件含原录像聚类成对区间。同费池化的双向名单验证和完整冷启动仍独立验收。均为 DEV 数据。

15 段排球剪辑共读取 1,081 帧，颜色四边形仅通过 15 帧，成对场线进一步确认 13 帧。两向 COURT 的 HOTA 增量为 0.000242/0.000901。等人数图像中轴对照逐行同结果，轨迹相对位置持平或略高。完整球场投影在这批转播画面上的主要限制是覆盖。首次报告因为零覆盖剪辑中缺失 line_frames 字段而退出，已修正为零。沿用原封存预测及已经产生的官评记录。

[预登记](face_sports_court_lines_20261203_PROTOCOL.md)
