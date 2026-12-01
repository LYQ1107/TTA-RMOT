"""Verify NAS data against the locally sealed experiment archives."""
import argparse
from pathlib import Path
from scripts.a800_face_verify_witness_backup import check
from scripts.a800_face_delayed_online import OUT,file_sha,atomic_json
from scripts.a800_face_conditional_transfer import PUBLIC


def verify(tag,roots,extra):
    paths={p.resolve():file_sha(p) for root in roots for p in root.rglob('*')
           if not p.is_symlink() and p.is_file() and not p.name.endswith(('-wal','-shm'))}
    for p in map(Path,extra):paths[p.absolute()]=file_sha(p)
    return check(Path('a100_runs')/(tag+'_backup_20261201.json'),paths)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('tag',choices=['code','full','aligned','exchange','count']);tag=parser.parse_args().tag
    if tag=='code':
        result=verify('face_delayed_code',[],['flex_uda/active/delayed_gaze.py','scripts/a800_face_delayed_online.py','scripts/a800_face_delayed_panel.py'])
    elif tag=='full':
        result=verify('face_delayed_full',[OUT],['scripts/a800_face_delayed_full.py','scripts/a800_face_delayed_oracle.py','scripts/a800_face_delayed_report.py'])
    elif tag=='count':
        from scripts.a800_face_pair_count_recheck import OUT as PROBE
        from scripts.a800_face_paid_pair_count import OUT as FULL
        result=verify('face_paid_count',[PROBE,FULL],['scripts/a800_face_paid_pair_count.py','scripts/a800_face_pair_count_recheck.py',
            'scripts/a800_face_delayed_synthesis.py',PUBLIC/'face_delayed_findings_20261201.md',PUBLIC/'face_paid_pair_count_20261201.json'])
    elif tag=='exchange':
        from scripts.a800_face_foveal_exchange import OUT as EX
        from scripts.a800_face_foveal_equal_two import OUT as TWO
        result=verify('face_delayed_exchange',[EX,TWO],['scripts/a800_face_foveal_exchange.py','scripts/a800_face_foveal_equal_two.py',
            'scripts/a800_face_delayed_synthesis.py',PUBLIC/'face_delayed_findings_20261201.md',PUBLIC/'face_delayed_findings_20261201.png',
            PUBLIC/'face_foveal_equal_two_20261201.json',PUBLIC/'face_foveal_exchange_20261201.json'])
    else:
        from scripts.a800_face_delayed_peer import OUT as PEER
        from scripts.a800_face_delayed_aligned import OUT as ALIGNED
        result=verify('face_delayed_aligned',[PEER,ALIGNED],['scripts/a800_face_delayed_peer.py','scripts/a800_face_delayed_aligned.py','scripts/a800_face_delayed_aligned_report.py'])
    atomic_json(PUBLIC/('face_delayed_NAS_'+tag+'_20261201.json'),result)
    print(result)
