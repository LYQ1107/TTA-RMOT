"""Validate the paid source reproduction against the preceding experiment."""
from collections import Counter, defaultdict
from pathlib import Path

from scripts.a800_face_scene_route import NAME, OUT, PUBLIC, bank, live, previous


def load(seal, key):
    r=bank.read(seal)
    assert not r['GT_open_attempts']
    out={}
    for fn,h in r['files'].items():
        path=Path(fn)
        assert live.sha(path)==h
        rows=bank.read(path)[key]
        assert not out.keys()&rows.keys()
        out.update(rows)
    return out


def main():
    guard=bank.generation_guard()
    prior=previous.OUT/'measured_before_GT.json'
    new=OUT/'replies_before_GT.json'
    old=load(prior,'packets')
    got=load(new,'rows')
    assert old.keys()==got.keys()
    units=bank.read(OUT/'plan.json')['units']
    counts=defaultdict(Counter)
    out={}
    for i,rows in got.items():
        d=units[int(i)]['case']['pair']
        c=counts[d]
        for a,b in zip(rows,old[i],strict=True):
            assert a['frame']==b['frame'] and a['image']==b['image_sha']
            for field in ('q','track','current_count'):
                assert a['offers']['SOURCE'][field]==b['offers']['FIRST'][field]
            x,y=a['answers']['SOURCE'],b['answers']['FIRST']
            assert x['visual_tokens']==y['visual_tokens'] and x['input_tokens']==y['input_tokens']
            assert x['render']==b['poses'][0]['render'] and x['causal_frames']==b['poses'][0]['frames']
            p,q=x['yes_probability_fp32'],y['yes_probability_fp32']
            c.update(slots=1,exact_soft=int(p==q),changed_threshold=int((p>=.8)!=(q>=.8)))
            out[d]=max(out.get(d,0.),abs(p-q))
    assert sum(r['slots'] for r in counts.values())==1934 and not guard
    bank.atomic_json(PUBLIC/(NAME+'_parity.json'),dict(before=live.sha(prior),new=live.sha(new),
             same_source_render=True,directions=counts,max_probability_error=out,GT_open_attempts=0))
    print('verified 1934 source addresses and exact rendered inputs',flush=True)


if __name__=='__main__':
    main()
