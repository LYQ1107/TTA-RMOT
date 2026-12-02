#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
pareto_env=/data2/user/TTA-RMOT-assets/teacher-p1/env/bin/python
out=a100_runs/visual_classical_20261121/six_direction_20261122/face_causal_pareto_kd_20261202
mkdir -p "$out"
echo "$$" > "$out/controller.pid"
for phase in wait_primary launch seal evaluate; do
    "$pareto_env" -u -m scripts.a800_face_causal_pareto_kd "$phase"
done
for phase in generate evaluate; do
    "$pareto_env" -u -m scripts.a800_face_causal_pareto_counts "$phase"
done
