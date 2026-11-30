"""Compare actual teacher requests in the two frozen uniform answer banks."""
from collections import Counter
import json

from scripts.a800_face_conditional_transfer import PUBLIC, read, atomic_json
from scripts.a800_face_measurement_tables import table


def main():
    inventory = read(PUBLIC / 'face_full_budget_inventory_20261201.json')
    results = {}
    for key, item in inventory['units'].items():
        direction = key.split('/')[0]
        counts = results.setdefault(direction, Counter())
        single, routed = (item['uniform'][v] for v in ('SINGLE', 'FACE'))
        counts['units'] += 1
        counts['identical_files'] += single['sha256'] == routed['sha256']
        with open(single['path']) as left, open(routed['path']) as right:
            for first, second in zip(left, right, strict=True):
                a, b = json.loads(first), json.loads(second)
                assert a['uid'] == b['uid'] and a['query'] == b['query']
                assert a['frozen_weight_sha256'] == b['frozen_weight_sha256']
                same = a['teacher_request_id'] == b['teacher_request_id']
                same_answer = a['probability'] == b['probability']
                assert not same or same_answer
                counts['total'] += 1
                counts['different_request_id'] += not same
                counts['different_probability'] += not same_answer
                counts['different_at_half'] += (a['probability'] >= .5) != (b['probability'] >= .5)
    fields = ('units', 'identical_files', 'total', 'different_request_id', 'different_probability', 'different_at_half')
    rows = [[k, *[r[j] for j in fields]] for k,r in sorted(results.items())]
    assert sum(r[3] for r in rows) == 55019
    atomic_json(PUBLIC/'face_uniform_interface_audit_20261201.json',dict(results=results))
    (PUBLIC/'face_uniform_interface_audit_20261201.md').write_text('# 均匀对照在两个视觉接口上实际收到哪些不同的教师回答\n\n'+
        table(['方向','视频数','两文件 SHA 相同的视频数','每接口逻辑调用','请求 ID 不同','软答案不同','以 0.5 划分后答案不同'],rows)+
        '\n\n原 FACE_V6 选择 FOVEAL_CLEAN 时回到原外观裁剪。两种接口在 Dance 的每条已登记均匀判断有相同请求 ID 和软答案。KITTI、Sports 中两种接口只在部分判断上分开。表按封存请求与概率逐项比较，同一请求的两个相同答案只构成一次视觉观测。两个算法的完整逻辑预算仍各为 55,019。\n')


if __name__=='__main__':
    main()

