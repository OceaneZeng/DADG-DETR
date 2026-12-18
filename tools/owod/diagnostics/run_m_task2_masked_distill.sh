#!/usr/bin/env bash
set -euo pipefail

# Run from the server's shared checkout, with this script in the run's detached Git worktree.
repo=$PWD
source=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
out=$(dirname -- "$source")
run=m-task2-g1-2b-masked-distill-20261207
window=m-t2-g1-2b
mode=${2:-}
case "$mode" in
    attribution) run=m-task2-g1-2c-attribution-20261207; window=m-t2-g1-2c ;;
    finetune) run=m-task2-g1-2d-current-preservation-20261207; window=m-t2-g1-2d ;;
    g1-2e) run=m-task2-g1-2e-finetune-protection-20261208; window=m-t2-g1-2e ;;
    '') ;;
    *) exit 2 ;;
esac
ref=refs/owod/diagnostics/$run
python=/home/top/disks/new-hdd/conda_envs/tree-detr/bin/python
entry="$source/tools/owod/diagnostics/run_m_task2_masked_distill.py"
options=()
if [[ -n "$mode" ]]; then
    entry="$source/tools/owod/diagnostics/run_m_task2_current_preservation.py"
    options+=("$mode")
fi
commit=$(git -C "$source" rev-parse HEAD)
test "$out" = "$repo/output/dual-protocol-reactivation-20261201/$run"
test "$(git rev-parse "$ref")" = "$commit"
test -z "$(git -C "$source" status --porcelain)"
export PYTHONPATH="$source:$repo" CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 MKL_NUM_THREADS=2

if [[ ${1:-} = --preflight ]]; then
    export CUDA_VISIBLE_DEVICES=''
    exec "$python" -B -u "$entry" "${options[@]}" --output "$out" --preflight
fi

gpu=${1:?Specify a verified idle RTX 3090 UUID or --preflight}
case "$gpu" in
    GPU-a2f7ce6f-9b03-a686-f284-71386b9338e8|GPU-82ffd094-019f-1f3b-a428-70894db481d2|GPU-938ce8ba-8aa0-eefb-9a75-09fef406559d) ;;
    *) exit 2 ;;
esac
test -s "$out/preflight.json"
if [[ "$mode" = g1-2e ]]; then
    test "$(cat "$out/preflight-exit-code")" = 0
fi
test ! -e "$out/comparison.json"
tmux has-session -t '=zhy'
exec 9>"$out/startup.lock"
flock -n 9
if tmux list-windows -t '=zhy' -F '#{window_name}' | grep -Fxq "$window"; then exit 1; fi

job=$(cat <<'BASH'
set -euo pipefail
repo=$1 out=$2 source=$3 gpu=$4 commit=$5 python=$6 entry=$7
shift 7
cd "$repo"
exec >>"$out/console.log" 2>&1
exec 8>"$out/heartbeat.lock"
flock -n 8
if [[ -f "$out/exit-code" ]]; then
    mv "$out/exit-code" "$out/exit-code.$(date +%s)"
fi
trap 'status=$?; printf "%s\n" "$status" >"$out/exit-code.tmp"; mv "$out/exit-code.tmp" "$out/exit-code"' EXIT
if [[ ${1:-} = g1-2e ]]; then
    exec 7>"$(dirname "$out")/gpu-$gpu.lock"
    flock -n 7
fi
test "$(git -C "$source" rev-parse HEAD)" = "$commit"
test -z "$(git -C "$source" status --porcelain)"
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
        project["$uuid"]=1
    fi
done <<<"$apps"
count=0
for uuid in "${!project[@]}"; do
    test "$uuid" != GPU-3fab98a9-f8c9-967e-2820-19939b635d76
    awk -F', *' -v uuid="$uuid" '$1==uuid && $2=="NVIDIA GeForce RTX 3090" {found=1} END {exit !found}' <<<"$gpus"
    ((count+=1))
done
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
if [[ ${1:-} = g1-2e ]]; then
    apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits)
    awk -F', *' -v uuid="$gpu" '$1==uuid {found=1} END {exit found}' <<<"$apps"
fi
"$python" -B -u "$entry" "$@" --output "$out"
BASH
)
tmux new-window -d -P -F '#{pane_id} #{pane_pid}' -t '=zhy' -n "$window" /bin/bash -lc "$job" _ \
    "$repo" "$out" "$source" "$gpu" "$commit" "$python" "$entry" "${options[@]}"
