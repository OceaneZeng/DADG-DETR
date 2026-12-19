#!/usr/bin/env bash
# Run a pinned G1-5 or G1-6-11 recipe with the selected schedule in zhy.
set -euo pipefail

protocol=${1:?Supply m-owodb or s-owodb}
gpu_a=${2:?Supply the first idle RTX 3090 UUID}
gpu_b=${3:?Supply the second idle RTX 3090 UUID}
shift 3
schedule=50plus20
recipe=g1-5
resume=
for option in "$@"; do
    case "$option" in
        --g1-6-11) recipe=g1-6-11 ;;
        --compressed-10plus3|--ablation-50plus3)
            [[ "$schedule" == 50plus20 ]] || exit 2
            if [[ "$option" == --compressed-10plus3 ]]; then
                schedule=10plus3
            else
                schedule=50plus3-ablation
            fi ;;
        --resume) resume=--resume ;;
        *) exit 2 ;;
    esac
done
if [[ "$recipe" == g1-6-11 && "$schedule" == 50plus3-ablation ]]; then exit 2; fi
case "$protocol" in m-owodb|s-owodb) ;; *) exit 2 ;; esac
test "$gpu_a" != "$gpu_b"
for gpu in "$gpu_a" "$gpu_b"; do
    case "$gpu" in
        GPU-a2f7ce6f-9b03-a686-f284-71386b9338e8|GPU-82ffd094-019f-1f3b-a428-70894db481d2|GPU-938ce8ba-8aa0-eefb-9a75-09fef406559d) ;;
        *) exit 2 ;;
    esac
done

repo=$PWD
source=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
commit=$(git rev-parse --verify "refs/owod/formal/$recipe-50plus20^{commit}")
test "$(git -C "$source" rev-parse HEAD)" = "$commit"
test -z "$(git -C "$source" status --porcelain)"
queue="$repo/output/dual-protocol-reactivation-20261201"
suffix="$schedule-${commit:0:12}"
run="$recipe-${protocol%%-*}-$suffix"
out="$queue/$run"
plan="$out/$protocol/seed_42/benchmark_plan.json"
if [[ "$protocol" == s-owodb ]]; then
    test -s "$queue/$recipe-m-$suffix/m-owodb/seed_42/benchmark_complete.json"
fi
test ! -e "$out/$protocol/seed_42/${recipe//-/_}_stopped.json"
test ! -e "$out/$protocol/seed_42/benchmark_complete.json"
if [[ "$resume" == --resume ]]; then test -s "$plan"; else test ! -e "$plan"; fi
mkdir -p "$out"
tmux has-session -t '=zhy'
exec 9>"$out/startup.lock"
flock -n 9
if tmux list-windows -t '=zhy' -F '#{window_name}' | grep -Fxq "$run"; then exit 1; fi

job=$(cat <<'BASH'
set -euo pipefail
repo=$1 source=$2 queue=$3 out=$4 protocol=$5 gpu_a=$6 gpu_b=$7 commit=$8 resume=$9 schedule=${10} recipe=${11}
cd "$repo"
exec >>"$out/console.log" 2>&1
exec 8>"$out/heartbeat.lock"
flock -n 8
if [[ -f "$out/exit-code" ]]; then mv "$out/exit-code" "$out/exit-code.$(date +%s)"; fi
trap 'code=$?; printf "%s\n" "$code" >"$out/exit-code.tmp"; mv "$out/exit-code.tmp" "$out/exit-code"' EXIT
exec 6>"$queue/g1-5-protocol.lock" 7>"$queue/gpu-$gpu_a.lock" 10>"$queue/gpu-$gpu_b.lock"
flock -n 6
flock -n 7
flock -n 10
test "$(git -C "$source" rev-parse HEAD)" = "$commit"
test -z "$(git -C "$source" status --porcelain)"
gpus=$(nvidia-smi --query-gpu=uuid,name,pci.bus_id,memory.used --format=csv,noheader,nounits)
apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits)
printf '%s\n%s\n%s\n' "$(date -Is)" "$gpus" "$apps" >>"$out/resource-admission.log"
for gpu in "$gpu_a" "$gpu_b"; do
    awk -F', *' -v id="$gpu" '$1==id && $2=="NVIDIA GeForce RTX 3090" && $4+0<=32 {ok=1} END {exit !ok}' <<<"$gpus"
done
declare -A used=(["$gpu_a"]=1 ["$gpu_b"]=1)
while IFS=', ' read -r uuid pid; do
    [[ "$pid" =~ ^[0-9]+$ ]] || continue
    test "$uuid" != "$gpu_a" && test "$uuid" != "$gpu_b" || exit 1
    directory=$(readlink -f "/proc/$pid/cwd" 2>/dev/null || true)
    executable=$(readlink -f "/proc/$pid/exe" 2>/dev/null || true)
    if [[ "$directory" = "$repo" || "$directory" = "$repo/"* || "$executable" = */tree-detr/bin/python* ]]; then
        awk -F', *' -v id="$uuid" '$1==id && $2=="NVIDIA GeForce RTX 3090" {ok=1} END {exit !ok}' <<<"$gpus"
        test "$uuid" != GPU-3fab98a9-f8c9-967e-2820-19939b635d76
        used["$uuid"]=1
    fi
done <<<"$apps"
test "${#used[@]}" -le 3
printf '%s\n' "$BASHPID" >"$out/runner.pid"
printf '%s\n' "$TMUX_PANE" >"$out/tmux-pane"
printf '%s\n' "$gpu_a,$gpu_b" >"$out/gpu-uuid"
printf '%s source=%s shared_checkout=%s GPUs=%s\n' "$(date -Is)" "$commit" "$(git rev-parse HEAD)" "$gpu_a,$gpu_b"
export CUDA_VISIBLE_DEVICES="$gpu_a,$gpu_b" CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONPATH="$source/models/ops:$source:$repo" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1
python=/home/top/disks/new-hdd/conda_envs/tree-detr/bin/python
"$python" -B -m torch.distributed.run --standalone --nproc_per_node 2 "$source/tools/owod/server_cuda_check.py" --instances --decoder-bbox
command=("$python" -B "$source/tools/owod/run_benchmark.py" "--$recipe" --method discovery --instance-mode matched
    --discovery-scoring focal --recipe ow-detr-paper --manifest "$repo/data/owod/$protocol/split_manifest.json"
    --backbone-weights "$repo/pretrained/dino_resnet50.pth" --output-dir "$out" --gpus "$gpu_a,$gpu_b"
    --nproc-per-node 2 --batch-size 1 --num-workers 4 --seed 42 --activation-checkpointing)
if [[ "$schedule" == 10plus3 ]]; then command+=(--compressed-10plus3); fi
if [[ "$schedule" == 50plus3-ablation ]]; then command+=(--ablation-50plus3); fi
if [[ "$resume" == --resume ]]; then command+=("$resume"); fi
"${command[@]}"
BASH
)

tmux new-window -d -P -F '#{pane_id} #{pane_pid}' -t '=zhy' -n "$run" /bin/bash -lc "$job" _ \
    "$repo" "$source" "$queue" "$out" "$protocol" "$gpu_a" "$gpu_b" "$commit" "$resume" "$schedule" "$recipe"
