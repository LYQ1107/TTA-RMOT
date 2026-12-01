"""Check the NAS snapshot against the seals produced before each official run."""
import argparse
from pathlib import Path

from scripts.a800_face_membership_value import OUT, read, file_sha, atomic_json
from scripts.a800_face_membership_countmatch import OUT as COUNT
from scripts.a800_face_membership_cold import OUT as COLD
from scripts.a800_face_verify_witness_backup import check
from scripts.a800_face_conditional_transfer import PUBLIC


def main(stage):
    files={}
    def add(p,digest=None):
        path=Path(p).absolute()
        files[path]=digest or file_sha(path)
    if stage=='full':
        for root in (OUT,COUNT):
            master=root/'before_GT.json'
            add(master);add(root/'official_eval.json')
            data=read(master)
            for directory,digest in data['units'].items():
                seal=Path(directory)/'sealed.json'
                add(seal,digest)
                for rel,h in read(seal)['files'].items():add(seal.parent/rel,h)
            for t in data['tasks']:
                folder=Path(t['folder'])
                final=folder/'official_completion.json';add(final)
                receipt=read(final)
                add(folder/'results/pedestrian_detailed.csv',receipt['detailed_sha256'])
                s=folder/'predictions_seal.json';add(s,receipt['prediction_seal_sha256'])
                for ep in read(s)['episodes']:add(ep['prediction_path'],ep['prediction_sha256'])
        for d in OUT.joinpath('logs').glob('*'):add(d)
    if stage=='cold':
        for d in COLD.rglob('*'):
            if d.is_file():add(d)
    add('flex_uda/active/membership_value.py');add('research_log.md')
    for pattern in ('scripts/a800_face_membership*.py',):
        for f in Path.cwd().glob(pattern):add(f)
    for f in PUBLIC.glob('face_membership*'):
        if 'nas_' not in f.name:add(f)
    receipt=Path(f'a100_runs/face_membership_{stage}_backup_20261201.json')
    result=check(receipt,files)
    result['source_git_head']=read(receipt)['git_head']
    atomic_json(PUBLIC/f'face_membership_nas_{stage}_20261201.json',result)
    print(result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['full','cold'])
    main(parser.parse_args().stage)

