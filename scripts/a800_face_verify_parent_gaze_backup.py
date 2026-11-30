"""Verify paired live parent-gaze predictions, review histories and prequential shape diagnostics."""
import hashlib
import subprocess
from pathlib import Path
from scripts.a800_face_verify_witness_backup import check
from scripts.a800_face_conditional_transfer import PUBLIC,read,file_sha,atomic_json
from scripts.a800_face_parent_gaze import OUT
from scripts.a800_face_shape_witness import OUT as SHAPE

LOG=Path('a100_runs/face_identity_scope_logs_20261201')

def run():
    files={}
    def add(path,h=None):
        p=Path(path).absolute();files[p]=h or file_sha(p)
    add(OUT/'before_GT.json');add(OUT/'official_eval.json')
    for d,h in read(OUT/'before_GT.json').items():
        f=Path(d);s=f/'sealed.json';add(s,h)
        r=read(s);assert not r['GT_open_attempts'] and not r['cache_hits']
        for n,h in r['files'].items():add(f/n,h)
        for t in r['tasks']:
            v=Path(t['folder']);o=v/'official_completion.json';add(o);rec=read(o)
            add(v/'results/pedestrian_detailed.csv',rec['detailed_sha256'])
            p=v/'predictions_seal.json';add(p,rec['prediction_seal_sha256'])
            for ep in read(p)['episodes']:add(ep['prediction_path'],ep['prediction_sha256'])
    add(SHAPE/'forecasts_before_GT.json')
    for k,h in read(SHAPE/'forecasts_before_GT.json').items():add(k,h)
    receipt=read(LOG/'parent_gaze_backup.json')
    for rel in receipt['included_files']:
        if rel.startswith('docs/a100_six_direction_20261122/face_') or rel in {
            f'scripts/a800_face_{k}.py' for k in ('parent_gaze','witness_synthesis','shape_witness','verify_parent_gaze_backup')}:
            blob=subprocess.check_output(['git','show',receipt['git_head']+':'+rel])
            add(rel,hashlib.sha256(blob).hexdigest())
    result=check(LOG/'parent_gaze_backup.json',files)
    atomic_json(PUBLIC/'face_parent_gaze_nas_20261201.json',result)
    print(result)


if __name__=='__main__':run()

