"""Count true full-budget inputs/verified fixed-step receipts without running an additional fit."""
import json
from pathlib import Path
from collections import Counter

from scripts.a800_face_conditional_transfer import PUBLIC,V6,read,file_sha,atomic_json
from scripts.a800_face_chromatic import cases,generation_guard
from scripts.a800_face_v6_fixed_kd import DEST as FIRST
from scripts.a800_face_kitti_kd_controls import DEST as KITTI
from scripts.a800_foveated_route1_v6_primary import V4_DIR

def run():
    guard=generation_guard();rows={};tot=Counter()
    for c in cases():
        p,v=c['pair'],c['evaluated_video'];key=Path('units')/p/v
        budget=read(V6/key/'generation_complete.json')['full_logical_budget']
        inputs={};heads={};order=None
        for view,origin in [('SINGLE',V4_DIR),('FACE',V6)]:
            path=origin/key/'uniform_nested_answers.jsonl';digest=file_sha(path)
            ids=[json.loads(s)['uid'] for s in path.read_text().splitlines()]
            assert len(ids)==len(set(ids))==budget
            if order is None:order=ids
            else:assert ids==order
            inputs[view]=dict(path=str(path),sha256=digest)
            for root in (FIRST,KITTI):
                rp=root/key/view/'FULL/receipt.json'
                if not rp.exists():continue
                rec=read(rp)
                assert rec['input_dims']==9352 and rec['steps']==rec['fit']['fit']['steps']==4800
                assert not rec['GT_open_attempts'] and rec['teacher_log_sha256']==digest and rec['logical_budget']==budget
                heads[view]=dict(path=str(rp),sha256=file_sha(rp));break
        rows[p+'/'+v]=dict(budget=budget,uniform=inputs,exact_receipts_in_registered_roots=heads)
        tot['units']+=1;tot['each_view_full_calls']+=budget;tot['known_exact_both']+=int(len(heads)==2)
    assert len(rows)==148 and not guard
    atomic_json(PUBLIC/'face_full_budget_inventory_20261201.json',dict(units=rows,summary=tot,new_fits=0,new_teacher_calls=0,
        GT_open_attempts=0,scope='SOTA route fixed4800 and official KITTI follow-up receipt roots, full-budget only'))
    print(dict(tot))

if __name__=='__main__':run()

