# 遮挡范围内的物理与指代容量

【ORACLE，仅诊断】封存后使用真值选择候选。保持原 H100 人数且不改 tracker ID。

| 方向 | 方法 | HOTA | HOTA 差 | AssA | 交换 | 新增匹配 | 失去匹配 |
|---|---|---|---|---|---|---|---|
| C1 | BASE | 40.420 | 0.000 | 33.062 | 0 | 0 | 0 |
| C1 | PHYSICAL_ORACLE | 40.420 | -0.000 | 33.062 | 13 | 1 | 1 |
| C1 | REFER_ANCHORED_ORACLE | 40.422 | 0.002 | 33.062 | 17 | 17 | 0 |
| C1 | REFER_ALL_ORACLE | 40.520 | 0.099 | 33.107 | 689 | 689 | 0 |
| C6 | BASE | 37.481 | 0.000 | 33.825 | 0 | 0 | 0 |
| C6 | PHYSICAL_ORACLE | 37.482 | 0.000 | 33.826 | 11 | 1 | 1 |
| C6 | REFER_ANCHORED_ORACLE | 37.486 | 0.005 | 33.824 | 48 | 48 | 0 |
| C6 | REFER_ALL_ORACLE | 37.551 | 0.069 | 33.792 | 882 | 882 | 0 |

全部 50 单元，实际新增官评 60 份。差值衡量这三种真值介入的实际表现。

[另行登记](face_dance_occlusion_ownership_20261203_CAPACITY_PROTOCOL.md) · [完整记录](face_dance_occlusion_ownership_20261203_CAPACITY.json)
