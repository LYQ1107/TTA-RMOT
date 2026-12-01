"""Evaluate new spatial predictions after verifying all generation receipts."""
from pathlib import Path

from scripts.a800_face_spatial_factor import ROOT,read,file_sha,atomic_json
from scripts.a800_face_identity_edge_full import official_part


def main():
    master=read(ROOT/'full_seal.json')
    assert len(master['units'])==148
    new=[]
    for path,h in master['units'].items():
        path=Path(path)/'sealed.json'
        assert file_sha(path)==h
        receipt=read(path)
        assert receipt['gt']==0
        if not receipt['alias']:
            new.extend(receipt['tasks'])
    atomic_json(ROOT/'work_seal.json',dict(tasks=new,units=master['units'],full=file_sha(ROOT/'full_seal.json')))
    official_part(ROOT/'work_seal.json',ROOT/'official.json')


if __name__=='__main__':
    main()
