"""Stream the NAS archive and independently verify source selections, journals and evaluations."""
import argparse
from pathlib import Path
import hashlib
import tarfile
from scripts.a800_face_balanced_gaze import OUT, PUBLIC, read, file_sha, atomic_json, master_path
from scripts.a800_face_balanced_countmatch import DEST

LOG=Path('a100_runs/face_balanced_logs_20261201')


def verify(scope):
    receipt=read(LOG/(scope+'_backup.json'))
    path=Path(receipt['tar_path'])
    assert path.stat().st_size==receipt['tar_bytes']
    assert read(path.parent/'RECEIPT.json')==receipt
    expected={}
    def include(file,sha=None):
        file=Path(file).resolve()
        expected[str(file.relative_to(Path.cwd()))]=sha or file_sha(file)
    master=master_path(scope)
    include(master)
    tasks=[]
    for u,sha in read(master)['units'].items():
        u=Path(u)
        include(u/'sealed.json',sha)
        unit=read(u/'sealed.json')
        for k,h in unit['sha256'].items(): include(u/(k+'.jsonl'),h)
        tasks.extend(unit['tasks'])
    if scope=='pilot':
        include(DEST/'all_sealed_before_GT.json')
        tasks+=read(DEST/'all_sealed_before_GT.json')['tasks']
    for t in tasks:
        d=Path(t['folder'])
        official=d/'official_completion.json'
        evaluation=read(official)
        assert evaluation['status']=='PASS'
        include(official)
        include(d/'results/pedestrian_detailed.csv',evaluation['detailed_sha256'])
        include(d/'predictions_seal.json',evaluation['prediction_seal_sha256'])
        for ep in read(d/'predictions_seal.json')['episodes']:
            include(ep['prediction_path'],ep['prediction_sha256'])
    outstanding=dict(expected)
    digest=hashlib.sha256()
    class DigestReader:
        def __init__(self,source):
            self.source=source
        def read(self,n):
            block=self.source.read(n)
            digest.update(block)
            return block
    with path.open('rb') as source:
        reader=DigestReader(source)
        with tarfile.open(fileobj=reader,mode='r|gz',bufsize=1<<20) as tar:
            for item in tar:
                if item.name in outstanding:
                    assert item.isfile() and hashlib.sha256(tar.extractfile(item).read()).hexdigest()==outstanding.pop(item.name),item.name
        while reader.read(1<<20):
            pass
    assert digest.hexdigest()==receipt['tar_sha256']
    assert not outstanding, list(outstanding)[:3]
    atomic_json(PUBLIC/f'face_balanced_{scope}_nas_20261201.json',dict(official_units=len(tasks),files=len(expected),
        archive=str(path),bytes=receipt['tar_bytes'],sha256=receipt['tar_sha256'],master_sha=file_sha(master)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('scope',choices=['pilot','full'])
    verify(p.parse_args().scope)

