"""Verify the NAS tar digest and selected sealed predictions, answers and TrackEval results."""
from pathlib import Path
import hashlib
import tarfile
from scripts.a800_face_conditional_transfer import PUBLIC,read,file_sha,atomic_json
from scripts.a800_face_identity_witness import ROOT as WITNESS
from scripts.a800_face_epipolar import ROOT as GEO
from scripts.a800_face_facility_sports import ROOT as FACILITY
from scripts.a800_face_expression_facility import ROOT as SHADOW

LOG=Path('a100_runs/face_identity_witness_logs_20261201')


def check(receipt,files):
    data=read(receipt)
    archive=Path(data['tar_path'])
    assert read(archive.parent/'RECEIPT.json')==data
    waiting={str(p.relative_to(Path.cwd())):h for p,h in files.items()}
    assert len(waiting)==len(files)
    with tarfile.open(archive,mode='r|gz') as tar:
        for entry in tar:
            if entry.name in waiting:
                assert entry.isfile()
                digest=hashlib.sha256()
                with tar.extractfile(entry) as f:
                    for block in iter(lambda:f.read(1<<20),b''):
                        digest.update(block)
                assert digest.hexdigest()==waiting.pop(entry.name),entry.name
    assert not waiting and archive.stat().st_size==data['tar_bytes'] and file_sha(archive)==data['tar_sha256']
    return dict(archive=str(archive),sha256=data['tar_sha256'],bytes=data['tar_bytes'],checked_files=len(files))


def audit():
    reports={}
    for key,roots in [('contract',[]),('pilot',[WITNESS/'replay',WITNESS/'live',GEO,SHADOW]),('sports',[FACILITY])]:
        files={}
        def add(p,h=None):
            p=Path(p).absolute()
            files[p]=h or file_sha(p)
        for d in roots:
            m=d/'all_sealed_before_GT.json'
            add(m)
            meta=read(m)
            for loc,sha in meta.get('files',{}).items():add(loc,sha)
            for t in meta.get('tasks',[]):
                folder=Path(t['folder'])
                o=folder/'official_completion.json'
                add(o)
                result=read(o)
                add(folder/'results/pedestrian_detailed.csv',result['detailed_sha256'])
                s=folder/'predictions_seal.json'
                add(s,result['prediction_seal_sha256'])
                for ep in read(s)['episodes']:add(ep['prediction_path'],ep['prediction_sha256'])
            for s in d.rglob('sealed.json'):
                add(s)
                for f in ('answers.jsonl','batches.json','geometry.json'):
                    if (s.parent/f).is_file():add(s.parent/f)
        if key=='contract':
            add('flex_uda/active/identity_witness.py')
            add('scripts/a800_face_identity_witness.py')
        reports[key]=check(LOG/(key+'_backup.json'),files)
    atomic_json(PUBLIC/'face_identity_witness_nas_20261201.json',reports)
    print(reports)


if __name__=='__main__':audit()

