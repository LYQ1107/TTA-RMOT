"""Read back all sealed observations, experiments and committed reports from the NAS."""
from pathlib import Path
import hashlib
import subprocess
from scripts.a800_face_grounded_reply import OUT as IMAGES
from scripts.a800_face_object_stream import OUT as STREAM
from scripts.a800_face_object_interaction import OUT as SIGNED
from scripts.a800_face_object_query import OUT as PROBE, PUBLIC, atomic_json, read, file_sha
from scripts.a800_face_verify_witness_backup import check

RECEIPT=Path('a100_runs/face_object_grounding_backup_20261201.json')


def main():
    roots=[IMAGES,STREAM,SIGNED,PROBE]
    roots.extend([p.with_name(p.name.replace('_fixed','')) for p in (SIGNED,PROBE)])
    need={}
    for root in roots:
        m=root/'before_GT.json'
        need[m]=file_sha(m)
        for p,h in read(m)['files'].items():need[Path(p)]=h
    snap=read(RECEIPT)
    for rel in snap['included_files']:
        if Path(rel).is_file() and (rel=='research_log.md' or rel.startswith(('scripts/a800_face_object','scripts/a800_face_grounded_reply','flex_uda/active/object_query','docs/a100_six_direction_20261122/face_object','docs/a100_six_direction_20261122/face_grounded_reply','docs/a100_six_direction_20261122/face_focal_crowding_report','docs/a100_six_direction_20261122/face_ownership_pilot_report'))):
            blob=subprocess.check_output(['git','show',snap['git_head']+':'+rel])
            need[Path(rel).absolute()]=hashlib.sha256(blob).hexdigest()
    result=check(RECEIPT,need)
    atomic_json(PUBLIC/'face_object_grounding_nas_20261201.json',result)
    print(result,flush=True)


if __name__=='__main__':main()

