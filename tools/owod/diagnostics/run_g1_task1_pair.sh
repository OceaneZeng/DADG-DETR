#!/usr/bin/env bash
set -euo pipefail

mode=${1:?Supply a registered G1 experiment mode}
arm=${3:-}
single_parent_arm=false
case "$mode" in
    G1-3a) run=s-task1-g1-3a-paired-novelty-20261208; window=s-t1-g1-3a; entry=run_s_task1_paired_novelty.py ;;
    G1-3b) run=s-task2-g1-3b-masked-pair-20261208; window=s-t2-g1-3b; entry=run_task2_masked_pair.py ;;
    G1-4a) run=m-task1-g1-4a-clean-parent-20261208; window=m-t1-g1-4a; entry=run_m_task1_clean_parent.py ;;
    G1-4a-matched)
        case "$arm" in control|novelty_only) ;; *) exit 2 ;; esac
        run=m-task1-g1-4a-matched-${arm//_/-}-20261208
        window=m-t1-g1-4a-${arm//_/-}
        single_parent_arm=true
        entry=run_m_task1_clean_parent.py ;;
    G1-4b) run=m-task2-g1-4b-matched-chain-20261208; window=m-t2-g1-4b; entry=run_task2_masked_pair.py ;;
    G1-4c)
        case "$arm" in control|novelty_only) ;; *) exit 2 ;; esac
        run=m-task1-g1-4c-${arm//_/-}-20261209
        window=m-t1-g1-4c-${arm//_/-}
        single_parent_arm=true
        entry=run_m_task1_clean_parent.py ;;
    G1-4c-task2)
        case "$arm" in same-parent|paired-parents) ;; *) exit 2 ;; esac
        run=m-task2-g1-4c-$arm-20261209
        window=m-t2-g1-4c-$arm
        entry=run_task2_masked_pair.py ;;
    G1-4c-replay)
        run=m-task2-g1-4c-increment-replay-20261209
        window=m-t2-g1-4c-replay
        entry=replay_m_task2_g1_4c_increment.py ;;
    G1-4c-rank)
        case "$arm" in rank-0|rank-025) ;; *) exit 2 ;; esac
        run=m-task2-g1-4c-$arm-20261209
        window=m-t2-g1-4c-$arm
        entry=run_m_task2_g1_4c_rank_ablation.py ;;
    G1-4c-round3)
        run=m-task2-g1-4c-rank-0-round3-replay-20261209
        window=m-t2-g1-4c-round3
        entry=replay_m_task2_g1_4c_increment.py ;;
    G1-4c-ft-ep3-eval)
        run=m-task2-g1-4c-ft-ep3-eval-20261210
        window=m-t2-g1-4c-ft-ep3-eval
        entry=replay_m_task2_g1_4c_increment.py ;;
    G1-4c-current-pos2)
        run=m-task2-g1-4c-current-pos2-20261209
        window=m-t2-g1-4c-current-pos2
        entry=run_m_task2_g1_4c_rank_ablation.py ;;
    G1-4c-current-errors)
        run=m-task2-g1-4c-current-errors-20261210
        window=m-t2-g1-4c-current-errors
        entry=replay_m_task2_current_errors.py ;;
    G1-4c-stage-loc-audit)
        run=m-task2-g1-4c-stage-loc-audit-20261210
        window=m-t2-g1-4c-stage-loc-audit
        entry=replay_m_task2_current_errors.py ;;
    G1-4c-inc-loc)
        run=m-task2-g1-4c-inc-loc-20261210
        window=m-t2-g1-4c-inc-loc
        entry=run_m_task2_g1_4c_increment_ablation.py ;;
    G1-4c-inc-distill)
        run=m-task2-g1-4c-inc-distill-20261210
        window=m-t2-g1-4c-inc-distill
        entry=run_m_task2_g1_4c_increment_ablation.py ;;
    G1-4c-inc-loc-distill)
        run=m-task2-g1-4c-inc-loc-distill-20261210
        window=m-t2-g1-4c-inc-loc-distill
        entry=run_m_task2_g1_4c_increment_ablation.py ;;
    *) exit 2 ;;
esac

gpu=${2:?Supply an observed idle RTX 3090 UUID}
case "$gpu" in
    GPU-a2f7ce6f-9b03-a686-f284-71386b9338e8|GPU-82ffd094-019f-1f3b-a428-70894db481d2|GPU-938ce8ba-8aa0-eefb-9a75-09fef406559d) ;;
    *) exit 2 ;;
esac

repo=$PWD
queue="$repo/output/dual-protocol-reactivation-20261201"
out="$queue/$run"
source="$out/source"
python=/home/top/disks/new-hdd/conda_envs/tree-detr/bin/python
commit=$(git rev-parse "refs/owod/diagnostics/$run")
test "$(git -C "$source" rev-parse HEAD)" = "$commit"
test -z "$(git -C "$source" status --porcelain)"
test "$(cat "$out/preflight-exit-code")" = 0
test -s "$out/preflight.json"
test ! -e "$out/comparison.json"
if "$single_parent_arm"; then test ! -e "$out/$arm/endpoint.json"; fi
sha=$(sha256sum "$out/input-plan.json" | cut -d ' ' -f1)
tmux has-session -t '=zhy'
exec 9>"$out/startup.lock"
flock -n 9
if tmux list-windows -t '=zhy' -F '#{window_name}' | grep -Fxq "$window"; then exit 1; fi

job=$(cat <<'BASH'
set -euo pipefail
repo=$1 out=$2 source=$3 python=$4 gpu=$5 commit=$6 sha=$7 entry=$8 mode=$9 arm=${10} single_parent_arm=${11}
cd "$repo"
exec >>"$out/console.log" 2>&1
exec 8>"$out/heartbeat.lock"
flock -n 8
if [[ -f "$out/exit-code" ]]; then mv "$out/exit-code" "$out/exit-code.$(date +%s)"; fi
trap 'code=$?; printf "%s\n" "$code" >"$out/exit-code.tmp"; mv "$out/exit-code.tmp" "$out/exit-code"' EXIT
exec 7>"$(dirname "$out")/gpu-$gpu.lock"
flock -n 7
test "$(git -C "$source" rev-parse HEAD)" = "$commit"
test -z "$(git -C "$source" status --porcelain)"
test "$(cat "$out/preflight-exit-code")" = 0
python3 - "$out/preflight.json" "$commit" "$sha" <<'PY'
import json
import sys

receipt = json.load(open(sys.argv[1]))
assert (receipt['commit'], receipt['plan_sha256']) == tuple(sys.argv[2:])
PY
gpus=$(nvidia-smi --query-gpu=uuid,name,memory.used --format=csv,noheader,nounits)
apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits)
printf '%s\n%s\n%s\n' "$(date -Is)" "$gpus" "$apps" >>"$out/resource-admission.log"
awk -F', *' -v uuid="$gpu" '$1==uuid && $2=="NVIDIA GeForce RTX 3090" && $3+0<=32 {found=1} END {exit !found}' <<<"$gpus"
declare -A project=()
while IFS=', ' read -r uuid pid; do
    [[ "$pid" =~ ^[0-9]+$ ]] || continue
    test "$uuid" != "$gpu"
    directory=$(readlink -f "/proc/$pid/cwd" 2>/dev/null || true)
    executable=$(readlink -f "/proc/$pid/exe" 2>/dev/null || true)
    if [[ "$directory" = "$repo" || "$directory" = "$repo/"* || "$executable" = */tree-detr/bin/python* ]]; then
        awk -F', *' -v uuid="$uuid" '$1==uuid && $2=="NVIDIA GeForce RTX 3090" {found=1} END {exit !found}' <<<"$gpus"
        test "$uuid" != GPU-3fab98a9-f8c9-967e-2820-19939b635d76
        project["$uuid"]=1
    fi
done <<<"$apps"
count=0
for uuid in "${!project[@]}"; do ((count+=1)); done
test "$count" -lt 3
printf '%s\n' "$BASHPID" >"$out/runner.pid"
printf '%s\n' "$TMUX_PANE" >"$out/tmux-pane"
printf '%s\n' "$gpu" >"$out/gpu-uuid"
printf '%s source=%s shared_checkout=%s GPU=%s\n' "$(date -Is)" "$commit" "$(git rev-parse HEAD)" "$gpu"
export PYTHONPATH="$source:$repo" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
"$python" -B -u - <<'PY'
import torch
from models.ops.functions.ms_deform_attn_func import MSDeformAttnFunction

assert torch.cuda.device_count() == 1
assert torch.cuda.get_device_name(0) == 'NVIDIA GeForce RTX 3090'
value = torch.rand(1, 16, 1, 4, device='cuda', requires_grad=True)
shapes = torch.tensor([[4, 4]], device='cuda')
starts = torch.tensor([0], device='cuda')
locations = torch.rand(1, 3, 1, 1, 2, 2, device='cuda')
weights = torch.rand(1, 3, 1, 1, 2, device='cuda')
MSDeformAttnFunction.apply(value, shapes, starts, locations, weights, 64).square().mean().backward()
torch.cuda.synchronize()
assert value.grad is not None and torch.isfinite(value.grad).all()
print('CUDA and MSDA forward/backward passed')
PY
apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits)
awk -F', *' -v uuid="$gpu" '$1==uuid {found=1} END {exit found}' <<<"$apps"
# Pinned checkouts from before the archive have a flat tools/owod directory.
scripts="$source/tools/owod"
if [[ -d "$scripts/diagnostics" ]]; then scripts="$scripts/diagnostics"; fi
command=("$python" -B -u "$scripts/$entry" --plan "$out/input-plan.json" --plan-sha256 "$sha" --output "$out")
if [[ "$entry" != run_m_task1_clean_parent.py ]]; then
    "${command[@]}"
elif "$single_parent_arm"; then
    "${command[@]}" --arm "$arm"
else
    "${command[@]}" --arm control
    "${command[@]}" --arm novelty_only
    "$python" -B - "$out" <<'PY'
from pathlib import Path
import sys

from tools.owod.protocol import read_json
from tools.owod.screening_data import write_json

out = Path(sys.argv[1])
arms = {arm: read_json(out / arm / 'endpoint.json') for arm in ('control', 'novelty_only')}
write_json(out / 'comparison.json', dict(state='complete', formal=False, author_test_evaluations=0, arms=arms))
PY
fi
BASH
)

tmux new-window -d -P -F '#{pane_id} #{pane_pid}' -t '=zhy' -n "$window" /bin/bash -lc "$job" _ \
    "$repo" "$out" "$source" "$python" "$gpu" "$commit" "$sha" "$entry" "$mode" "$arm" "$single_parent_arm"
