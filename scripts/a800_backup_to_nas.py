"""Snapshot important Route 1 code, configs, docs/reports, and key outputs/checkpoints to NAS (/data2/user/nas/A800)."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import time

ROOT = Path(__file__).resolve().parents[1]
NAS_DST = Path('/data2/user/nas/A800/FlexHook_TTA_Route1_20261129')

CODE_DIRS = ('flex_uda/active', 'flex_uda/a100', 'scripts', 'configs', 'docs/a100_six_direction_20261122')


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tag', type=str, required=True)
    p.add_argument('--compresslevel', type=int, choices=range(10), default=9, help='gzip level for this snapshot')
    p.add_argument('--extra', type=str, nargs='*', default=[])
    p.add_argument('--staging-root', type=Path, help='Pack locally for later transfer if the NAS mount is unavailable')
    args = p.parse_args()

    ts = time.strftime('%Y%m%d_%H%M%S')
    destination = NAS_DST if args.staging_root is None else args.staging_root.resolve()
    snap_dir = destination / f'{ts}_{args.tag}'
    snap_dir.mkdir(parents=True, exist_ok=True)

    # 1. Pack modified & Route-1 code + reports cleanly into a compressed tarball
    tar_path = snap_dir / 'code_and_reports.tar.gz'
    git_head = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    git_branch = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', '--abbrev-ref', 'HEAD'], text=True).strip()
    git_status = subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain'], text=True)

    included = []
    with tarfile.open(tar_path, 'w:gz', compresslevel=args.compresslevel) as tf:
        for rel in (
            'flex_uda/active/foveated_closed_form_core.py',
            'flex_uda/active/foveated_closed_form_runtime.py',
            'flex_uda/teacher/peripheral_foveal_views.py',
            'flex_uda/active/dual_transduct_v3.py',
            'flex_uda/active/unified_rsi_core.py',
            'flex_uda/active/frozen_appearance.py',
            'flex_uda/active/joint_observation_inputs.py',
            'flex_uda/a100/runtime.py',
            'configs/a100_paths.json',
            'scripts/a100_foveated_closed_form_contract.py',
            'scripts/a100_foveated_cold_cost_benchmark.py',
            'scripts/a800_bootstrap_six_direction_inputs.py',
            'scripts/a800_foveated_cold_cost_benchmark.py',
            'scripts/a800_foveated_cold_cost_v3_benchmark.py',
            'scripts/a800_foveated_cold_cost_v4_benchmark.py',
            'scripts/a800_foveated_cold_cost_v5_benchmark.py',
            'scripts/a800_foveated_route1_primary.py',
            'scripts/a800_foveated_route1_v2_primary.py',
            'scripts/a800_foveated_route1_v3_primary.py',
            'scripts/a800_foveated_route1_v3_ablation.py',
            'scripts/a800_foveated_route1_v31_final_and_ablation.py',
            'scripts/a800_foveated_route1_v4_primary.py',
            'scripts/a800_foveated_route1_v4_ablation.py',
            'scripts/a800_foveated_route1_v5_primary.py',
            'scripts/a800_foveated_route1_v5_ablation.py',
            'scripts/a800_backup_to_nas.py',
            'research_log.md',
        ):
            fp = ROOT / rel
            if fp.is_file():
                tf.add(fp, arcname=rel)
                included.append(rel)
        # Include any new Route-1 docs/json under docs/a100_six_direction_20261122
        for fp in sorted((ROOT / 'docs/a100_six_direction_20261122').glob('*foveated*')):
            if fp.is_file():
                rel = str(fp.relative_to(ROOT))
                tf.add(fp, arcname=rel)
                included.append(rel)
        for pat in ('*20261129*', '*20261130*'):
            for fp in sorted((ROOT / 'docs').glob(pat)):
                if fp.is_file():
                    rel = str(fp.relative_to(ROOT))
                    tf.add(fp, arcname=rel)
                    included.append(rel)
        for extra in args.extra:
            ep = Path(extra)
            if not ep.is_absolute():
                ep = ROOT / extra
            if ep.exists():
                arc = str(ep.relative_to(ROOT)) if ep.is_relative_to(ROOT) else ep.name
                tf.add(ep, arcname=arc)
                included.append(arc)

    receipt = dict(
        tag=args.tag,
        staging_only=args.staging_root is not None,
        gzip_level=args.compresslevel,
        timestamp=ts,
        git_branch=git_branch,
        git_head=git_head,
        tar_path=str(tar_path),
        tar_bytes=tar_path.stat().st_size,
        tar_sha256=sha256_file(tar_path),
        included_count=len(included),
        included_files=included,
        git_status_lines=len(git_status.splitlines()),
    )
    (snap_dir / 'RECEIPT.json').write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(receipt, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
