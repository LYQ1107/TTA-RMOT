"""Verify published measurements, sealed predictions, official metrics and paid question journals on NAS."""
from pathlib import Path
import argparse
from scripts.a800_face_verify_witness_backup import check
from scripts.a800_face_conditional_transfer import PUBLIC,read,file_sha,atomic_json
from scripts.a800_face_identity_scope import OUT as SCOPE
from scripts.a800_face_chromatic import OUT as COLOR

LOG=Path('a100_runs/face_identity_scope_logs_20261201')


def verify(kind):
    name,root,modes,stem=(
        ('identity_scope',SCOPE,('full','pilot'),'scope_full') if kind=='scope'
        else ('chromatic',COLOR,('replay','live'),'color_full'))
    files={}
    def add(path,expected=None):
        path=Path(path).absolute()
        if path not in files:
            files[path]=expected or file_sha(path)
        elif expected:
            assert files[path]==expected
    for fn in ('offline_by_video.json','original_actions_certified.json'):add(root/fn)
    for dst in (f'face_{name}_20261201.json',f'face_{name}_report_20261201.md',f'face_{name}_protocol_20261201.md'):
        add(PUBLIC/dst)
    for mode in modes:
        master=root/(mode+'_before_GT.json')
        add(master)
        m=read(master)
        for folder,h in m['files'].items():
            folder=Path(folder)
            add(folder/'sealed.json',h)
            s=read(folder/'sealed.json')
            assert s['GT_open_attempts']==0 and s['cache_hits']==0
            for fn,h in s.get('sha',s.get('files',{})).items():add(folder/fn,h)
        for t in m['tasks']:
            folder=Path(t['folder'])
            o=folder/'official_completion.json'
            add(o)
            receipt=read(o)
            add(folder/'results/pedestrian_detailed.csv',receipt['detailed_sha256'])
            p=folder/'predictions_seal.json'
            add(p,receipt['prediction_seal_sha256'])
            for ep in read(p)['episodes']:add(ep['prediction_path'],ep['prediction_sha256'])
    if root==COLOR:
        for s in (root/'measurements').glob('*/*/sealed.json'):
            add(s)
            add(s.parent/'measurements.npz',read(s)['sha'])
    report=check(LOG/(stem+'_backup.json'),files)
    atomic_json(PUBLIC/(f'face_{name}_nas_20261201.json'),report)
    print(report,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('kind',choices=['scope','color'])
    verify(parser.parse_args().kind)

