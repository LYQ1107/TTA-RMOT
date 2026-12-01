"""Verify project NAS files against the local frozen measurement and prediction trees."""
import argparse
from scripts.a800_face_delayed_backup_check import verify,PUBLIC,atomic_json
from scripts.a800_face_set_online import OUT as FULL
from scripts.a800_face_set_checks import OUT as CHECKS
from scripts.a800_face_set_direct import OUT as DIRECT
from scripts.a800_face_set_public_inputs import OUT as RAW
from scripts.a800_face_set_revisit import OUT as REVISIT
from scripts.a800_face_student_refresh import OUT as REFRESH

ARTIFACTS={
    'full':('face_set_online_full',[FULL],['scripts/a800_face_set_online.py','scripts/a800_face_set_online_report.py']),
    'raw':('face_set_raw_student',[RAW],['scripts/a800_face_set_public_inputs.py']),
    'checks':('face_set_final_checks',[CHECKS,DIRECT],['scripts/a800_face_set_direct.py','scripts/a800_face_set_prefix.py',
        'scripts/a800_face_set_checks.py','scripts/a800_face_set_synthesis.py',PUBLIC/'face_set_findings_20261201.md',
        PUBLIC/'face_set_findings_20261201.png']),
    'refresh':('face_set_refresh',[REFRESH,REVISIT],['scripts/a800_face_student_refresh.py','scripts/a800_face_set_revisit.py',
        PUBLIC/'face_student_refresh_20261201.md',PUBLIC/'face_set_revisit_20261201.md'])
}


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('part',choices=ARTIFACTS);a=ap.parse_args()
    result=verify(*ARTIFACTS[a.part])
    atomic_json(PUBLIC/('face_set_NAS_'+a.part+'_20261201.json'),result)
    print(result,flush=True)
