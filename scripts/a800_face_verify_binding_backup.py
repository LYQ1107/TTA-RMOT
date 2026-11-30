"""Verify new files and cite the previous immutable snapshot for identical reused outputs."""
from pathlib import Path
from scripts.a800_face_verify_witness_backup import check
from scripts.a800_face_conditional_transfer import PUBLIC,read,file_sha,atomic_json
from scripts.a800_face_binding_count import OUT as BIND
from scripts.a800_face_parent_witness import OUT as PARENT
from scripts.a800_face_parent_count_control import OUT as CONTROL
from scripts.a800_face_chromatic import OUT as COLOR
from scripts.a800_face_attribute_binding import OUT as FORECAST

LOG=Path('a100_runs/face_identity_scope_logs_20261201')


def run():
    files={};external=set()
    def add(path,expected=None):
        p=Path(path).absolute()
        if p not in files:files[p]=expected or file_sha(p)
        elif expected:assert files[p]==expected
    for root in (BIND,PARENT,CONTROL):
        ledger=root/'before_GT.json';add(ledger);add(root/'official_eval.json')
        for folder,h in read(ledger).items():
            p=Path(folder)/'sealed.json';add(p,h)
            for t in read(p)['tasks']:
                dst=Path(t['folder'])
                if not dst.is_relative_to(root):
                    if dst.is_relative_to(PARENT) and root==CONTROL:
                        assert dst/'predictions_seal.json' in files or (dst/'predictions_seal.json').absolute() in files
                        continue
                    assert dst.is_relative_to(COLOR) and dst.name=='COLOR'
                    external.add(str(dst))
                    continue
                o=dst/'official_completion.json';add(o)
                rec=read(o)
                add(dst/'results/pedestrian_detailed.csv',rec['detailed_sha256'])
                seal=dst/'predictions_seal.json';add(seal,rec['prediction_seal_sha256'])
                for ep in read(seal)['episodes']:add(ep['prediction_path'],ep['prediction_sha256'])
    for k,h in read(FORECAST/'forecasts_before_GT.json').items():add(k,h)
    for fn in ('forecasts_before_GT.json','offline.json'):add(FORECAST/fn)
    for pat in ('face_binding_*20261201.*','face_chromatic_attribution*20261201.*','face_parent_witness*20261201.*','face_parent_count_control*20261201.*'):
        for p in PUBLIC.glob(pat):
            if '_nas_' not in p.name:add(p)
    for fn in ('attribute_binding','binding_count','parent_witness','parent_count_control','chromatic_attribution','verify_binding_backup'):
        add('scripts/a800_face_'+fn+'.py')
    result=check(LOG/'binding_backup.json',files)
    old=read(PUBLIC/'face_chromatic_nas_20261201.json')
    assert Path(old['archive']).is_file()
    result['unchanged_previous_outputs']=len(external)
    result['previous_verified_snapshot']=old
    atomic_json(PUBLIC/'face_binding_nas_20261201.json',result)
    print(result,flush=True)


if __name__=='__main__':run()

