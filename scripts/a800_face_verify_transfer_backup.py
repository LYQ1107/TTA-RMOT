"""Read back the NAS snapshot and verify sealed Route 1 streams and TrackEval artifacts."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

from flex_tta.runtime.pf_receipts import atomic_json, file_sha
from scripts.a800_face_conditional_transfer import OUT, PUBLIC, read


GROUPS = {'replay':['replay','UNIFORM','SHUFFLE','pilot'], 'identity':['identity','dense_probe'], 'full':['full'], 'ranking':['projections','pair_laplacian'],'revisit':['revisit_pilot']}
LOG = Path('a100_runs/face_conditional_logs_20261201')


def check(stage):
    project = Path.cwd()
    receipt = read(LOG/(stage+'_backup.json'))
    archive = Path(receipt['tar_path'])
    assert read(archive.parent/'RECEIPT.json') == receipt
    assert archive.stat().st_size == receipt['tar_bytes'] and file_sha(archive)==receipt['tar_sha256']
    expected = {}
    units = 0
    for name in GROUPS[stage]:
        root = OUT/name
        for seal in root.rglob('predictions_seal.json'):
            official = seal.parent/'official_completion.json'
            done = read(official)
            assert done['status']=='PASS'
            expected[seal] = done['prediction_seal_sha256']
            expected[official] = file_sha(official)
            expected[seal.parent/'results/pedestrian_detailed.csv'] = done['detailed_sha256']
            for item in read(seal)['episodes']:
                expected[Path(item['prediction_path'])] = item['prediction_sha256']
            units += 1
        for seal in root.glob('C*/*/sealed.json'):
            unit = read(seal)
            expected[seal] = file_sha(seal)
            assert unit['GT_open_attempts']==0
            for key, filename in [('answers_sha','answers.jsonl'),('forecasts_sha','forecasts.jsonl'),('batches_sha','batches.json'),('journal_sha','answers.jsonl'),('checks_sha','confirmations.json')]:
                if key in unit and (key!='journal_sha' or name=='revisit_pilot'):
                    expected[seal.parent/filename] = unit[key]
        if name=='dense_probe':
            seal = root/'all_sealed_before_comparison.json'
            expected[seal] = file_sha(seal)
            for row in read(seal)['files']:
                expected[Path(row['path'])] = row['sha']
        if name=='pair_laplacian':
            seal=root/'sealed.json'
            expected[seal]=file_sha(seal)
            for item in read(seal)['units']:
                expected[Path(item['path'])]=item['sha']
    assert units == {'replay':1060,'identity':740,'full':568,'ranking':888,'revisit':12}[stage]
    remaining = {str(p.relative_to(project)):v for p,v in expected.items()}
    with tarfile.open(archive,'r|gz') as stream:
        for entry in stream:
            if entry.name in remaining:
                assert entry.isfile()
                assert hashlib.sha256(stream.extractfile(entry).read()).hexdigest()==remaining.pop(entry.name),entry.name
    assert not remaining,list(remaining)[:10]
    atomic_json(LOG/(stage+'_verified.json'),dict(stage=stage,official_units=units,verified_payloads=len(expected),
        path=str(archive),sha256=receipt['tar_sha256'],bytes=receipt['tar_bytes']))


def publish():
    rows = [read(LOG/(stage+'_verified.json')) for stage in GROUPS]
    assert sum(r['official_units'] for r in rows)==3268
    atomic_json(PUBLIC/'face_conditional_transfer_nas_20261201.json',dict(
        archives=rows,official_units=sum(r['official_units'] for r in rows),
        verified_payloads=sum(r['verified_payloads'] for r in rows)))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=[*GROUPS,'publish'])
    phase = parser.parse_args().phase
    publish() if phase=='publish' else check(phase)
