"""Replay the locked M Task 1 unknown selector on its fixed author endpoint."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "models/ops"), str(ROOT)]

import numpy as np
from pycocotools.coco import COCO
import torch
import torch.distributed as dist

from models.owod_benchmark_eval import evaluate_author_benchmark, overlaps, voc_prediction_box
from tools.owod.protocol import file_sha256, read_json
from tools.owod.screening_data import write_json
from util.box_ops import box_cxcywh_to_xyxy, box_iou


PREFLIGHT_SHA256 = "c173068d0aa037733a00194d2c3959d6e6f5de3b91822a5eff581d940c2b3a3e"
OUTPUT_FIELDS = ("pred_boxes", "pred_logits", "pred_objectness", "pred_novelty", "geometry_quality")
PREDICTION_FIELDS = ("scores", "labels", "boxes")
COUNT_FIELDS = {"unknown_gt", "unknown_predictions", "a_ose"}
PROTECTED_FIELDS = ("current_ap50", "known_ap50", "a_ose", "wi", "unknown_gt",
                    "unknown_predictions", "current_class_stats")
UNKNOWN_LABEL = 91


def choose(ranking, overlaps, count, fallback):
    """Keep a greedy IoU-distinct set or use the fixed-count fallback."""
    blocked = np.zeros(len(ranking), dtype=bool)
    chosen = []
    for query in ranking:
        if len(chosen) == count:
            break
        if not blocked[query]:
            chosen.append(query)
            blocked |= overlaps[query]
    if len(chosen) == count:
        return torch.tensor(chosen, dtype=torch.long), False
    return fallback, True


def select_locked_unknown(postprocessor, output, size, visible, canonical):
    indexed = postprocessor(output, size.reshape(1, 2), include_top_indices=True)[0]
    probabilities, categories, unknown = postprocessor.candidate_scores(output)
    if postprocessor.scoring != "focal":
        raise RuntimeError("The registered focal postprocessor is required")
    return select_from_native(output, size, visible, canonical, indexed, probabilities[0], categories, unknown[0])


def select_from_native(output, size, visible, canonical, indexed, probabilities, categories, raw):
    """Apply the locked rule to one row of the native postprocessor."""
    top = indexed["top_indices"]
    if (categories.tolist() != [*visible, UNKNOWN_LABEL]
            or top.numel() != 50 or not torch.equal(indexed["scores"], probabilities.flatten()[top])):
        raise RuntimeError("Unexpected native postprocessor output")
    if any(not torch.equal(indexed[key], canonical[key]) for key in PREDICTION_FIELDS):
        raise RuntimeError("Indexed and native postprocessing differ")

    native = {key: canonical[key].detach().cpu() for key in PREDICTION_FIELDS}
    mask = native["labels"] == UNKNOWN_LABEL
    original = (top[indexed["labels"] == UNKNOWN_LABEL] // categories.numel()).cpu()
    geometry = output["geometry_quality"][0]
    if (geometry.shape != raw.shape or not torch.isfinite(geometry).all()
            or not ((geometry >= 0) & (geometry <= 1)).all()):
        raise RuntimeError("Unexpected localization quality output")
    ranking = (raw * geometry).argsort(descending=True, stable=True).cpu()
    priorities = torch.empty_like(ranking)
    priorities[ranking] = torch.arange(ranking.numel(), 0, -1)
    raw = raw.cpu()
    if not torch.equal(native["scores"][mask], raw[original]):
        raise RuntimeError("Native unknown scores changed")

    h, w = size.unbind()
    boxes = box_cxcywh_to_xyxy(output["pred_boxes"][0])
    absolute = (boxes * torch.stack((w, h, w, h))).cpu()
    if not torch.equal(native["boxes"], absolute[(top // categories.numel()).cpu()]):
        raise RuntimeError("Native box coordinates changed")
    normalized = box_cxcywh_to_xyxy(output["pred_boxes"][0].cpu())
    overlap = box_iou(normalized, normalized)[0].numpy()
    product = ranking[:original.numel()]
    chosen, fallback = choose(ranking.tolist(), overlap > 0.5, original.numel(), product)
    retained = original[torch.isin(original, chosen)]
    entrants = chosen[~torch.isin(chosen, original)]
    entrants = entrants[priorities[entrants].argsort(descending=True)]
    ordered = torch.cat((retained, entrants))
    ordered = ordered[raw[ordered].argsort(descending=True, stable=True)]
    changed = {key: value.clone() for key, value in native.items()}
    changed["scores"][mask] = raw[ordered]
    changed["boxes"][mask] = absolute[ordered]
    return native, changed, {"changed": entrants.numel(), "fallback": fallback}


class PredictionObserver:
    def __init__(self, visible):
        self.visible = visible
        self.rows = []
        self.batches = 0

    def __call__(self, postprocessor, outputs, sizes, targets, results, *, samples):
        for index, (size, target, canonical) in enumerate(zip(sizes, targets, results)):
            output = {key: outputs[key][index:index + 1] for key in OUTPUT_FIELDS}
            native, candidate, selection = select_locked_unknown(
                postprocessor, output, size, self.visible, canonical)
            self.rows.append((int(target["image_id"]), native, candidate, selection))
        self.batches += 1


def verify_runtime(runtime):
    rank = int(os.environ.get("RANK", "-1"))
    if (os.environ.get("WORLD_SIZE") != "2" or rank not in (0, 1)
            or os.environ.get("LOCAL_RANK") != str(rank)):
        raise RuntimeError("Launch two local ranks through torch.distributed.run")
    if (torch.__version__.split("+")[0] != runtime["torch_version"]
            or torch.version.cuda != runtime["cuda_version"]):
        raise RuntimeError("Torch or CUDA version differs from the registered runtime")
    if (os.environ.get("CUDA_DEVICE_ORDER") != runtime["expected_device_order"]
            or os.environ.get("CUDA_VISIBLE_DEVICES") != ",".join(runtime["physical_devices"])):
        raise RuntimeError("CUDA device order or visibility differs from the registered runtime")
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"], text=True)
    uuids = dict(tuple(value.strip() for value in line.split(",")) for line in output.splitlines())
    if [uuids[index] for index in runtime["physical_devices"]] != runtime["uuid_rank_order"]:
        raise RuntimeError("Physical GPU UUID order differs from the registered runtime")
    return rank


def bind_inputs(preflight_path, benchmark_root):
    if file_sha256(preflight_path) != PREFLIGHT_SHA256:
        raise ValueError("The fixed runtime preflight has changed")
    binding = read_json(preflight_path)
    baseline = binding["source"]["commit"]
    subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor", baseline, "HEAD"], check=True)
    subprocess.run([
        "git", "-C", str(ROOT), "diff", "--exit-code", baseline, "--", "models", "datasets",
        "util", "tools/owod/strict_setting.py", "tools/owod/protocol.py",
    ], check=True)
    archived = binding["archived_run"]
    manifest_path = ROOT / binding["manifest"]["path"]
    validation_path = ROOT / binding["manifest"]["full_val"]
    checkpoint_path = benchmark_root / binding["checkpoint"]["remote_paths"][0]
    benchmark_path = benchmark_root / "m-owodb/seed_42/benchmark_plan.json"
    config_path = checkpoint_path.parent / "run_config.json"
    hashes = {
        manifest_path: binding["manifest"]["sha256"],
        validation_path: binding["manifest"]["full_val_sha256"],
        benchmark_path: archived["training_plan_sha256"],
        config_path: archived["config_sha256"],
        checkpoint_path: binding["checkpoint"]["sha256"],
    }
    for path, expected in hashes.items():
        if file_sha256(path) != expected:
            raise ValueError(f"Registered input changed: {path}")
    manifest = read_json(manifest_path)
    if (manifest["schema_version"] != 3 or manifest["protocol"] != "m-owodb"
            or len(manifest["evaluation"]["image_source_ids"]) != binding["manifest"]["author_evaluation_rows"]):
        raise ValueError("The original M-OWODB evaluation manifest is required")
    plan = read_json(benchmark_path)
    run = next(record for record in plan["runs"]
               if record["stage"] == 0 and record["phase"] == "increment")
    return binding, manifest, validation_path, checkpoint_path, run["command"]


def evaluation_arguments(parser, command, checkpoint, output, runtime):
    entry = command.index(str(ROOT / "main.py"))
    arguments = parser.parse_args([
        *command[entry + 1:], "--eval", "--resume", str(checkpoint), "--output_dir", str(output),
    ])
    if (arguments.batch_size != runtime["per_rank_batch"] or arguments.num_workers != runtime["eval_workers"]
            or arguments.owod_stage != 0 or arguments.owod_phase != "increment"
            or not arguments.owod_discovery or arguments.discovery_scoring != "focal"):
        raise ValueError("Evaluation arguments differ from the registered Task 1 runtime")
    return arguments


def save_predictions(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def merge_predictions(output, binding):
    native, candidate, selections = {}, {}, {}
    padding = 0
    for rank in range(2):
        shard = binding["runtime"]["rank_shards"][str(rank)]
        path = output / f"rank-{rank}.pt"
        record = torch.load(path, map_location="cpu", weights_only=True)
        rows = record["rows"]
        ids = [row[0] for row in rows]
        ids_digest = sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
        if (len(ids), ids_digest, record["batches"]) != (shard["samples"], shard["ids_sha256"], shard["batches"]):
            raise RuntimeError(f"Rank {rank} sampler changed")
        for image, baseline, locked, selection in rows:
            if image in native:
                padding += 1
                continue
            native[image], candidate[image], selections[image] = baseline, locked, selection
    if padding != 1 or len(native) != binding["manifest"]["unique_images"]:
        raise RuntimeError("Unexpected distributed evaluation coverage")
    return native, candidate, selections


def weighted_duplicates(predictions, coco, visible, specification):
    multiplicities = Counter(specification["image_source_ids"])
    assignments = Counter()
    for image, prediction in predictions.items():
        unknown = [ann for ann in coco.imgToAnns[image] if ann["category_id"] not in visible]
        targets = [ann["voc_bbox"] for ann in unknown]
        weight = multiplicities[coco.imgs[image]["owod_source_id"]]
        for box in prediction["boxes"][prediction["labels"] == UNKNOWN_LABEL].tolist():
            ious = overlaps(np.asarray(voc_prediction_box(box)), targets)
            if len(ious):
                best = int(ious.argmax())
                if ious[best] > specification["iou_threshold"] and not unknown[best].get("difficult", False):
                    assignments[unknown[best]["id"]] += weight
    return sum(count - 1 for count in assignments.values()), sorted(assignments)


def score_predictions(native, candidate, coco, visible, specification, archived, official):
    scores, matches, duplicates = {}, {}, {}
    for name, predictions in (("native", native), ("candidate", candidate)):
        metrics = evaluate_author_benchmark(
            predictions, coco, visible, [], visible, specification,
            include_matched_ids=True, include_current_stats=True,
        )
        matches[name] = metrics.pop("matched_annotation_ids")
        duplicates[name], assigned = weighted_duplicates(predictions, coco, set(visible), specification)
        if assigned != matches[name][-1]:
            raise RuntimeError(f"{name} duplicate attribution differs from the evaluator")
        scores[name] = metrics
    expected = archived["native_author_metrics"]
    tolerance = archived["floating_absolute_tolerance"]
    current = scores["native"]
    if any(current[key] != official[f"owod_{key}"] for key in expected):
        raise RuntimeError("Merged native scores differ from the official evaluation loop")
    reproduction = {
        key: current[key] == value if key in COUNT_FIELDS else abs(current[key] - value) <= tolerance
        for key, value in expected.items()
    }
    locked = scores["candidate"]
    protected = (all(locked[key] == current[key] for key in PROTECTED_FIELDS)
                 and all(matches["native"][label] == matches["candidate"][label] for label in visible))
    paired = {
        "u_recall": locked["u_recall"] > current["u_recall"],
        "precision": locked["unknown_precision"] > current["unknown_precision"],
        "duplicates": duplicates["candidate"] <= duplicates["native"],
    }
    return {
        **scores, "expected_native": expected, "native_reproduction": reproduction,
        "native_reproduced": all(reproduction.values()), "known_and_counts_identical": protected,
        "paired": paired, "duplicates": duplicates,
        "passed": all(reproduction.values()) and protected and all(paired.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--benchmark-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    from main import get_args_parser, main as evaluate

    benchmark_root = options.benchmark_root.resolve()
    output = options.output.resolve()
    if not output.is_relative_to(ROOT / "output") or output.is_relative_to(benchmark_root):
        raise ValueError("Use a separate output directory under the repository's output directory")
    binding, manifest, validation_path, checkpoint, command = bind_inputs(options.preflight, benchmark_root)
    runtime = binding["runtime"]
    rank = verify_runtime(runtime)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=False)
    visible = manifest["stages"][0]["active_classes"]
    arguments = evaluation_arguments(argparse.ArgumentParser(parents=[get_args_parser()]),
                                     command, checkpoint, output, runtime)
    observer = PredictionObserver(visible)
    try:
        official = evaluate(arguments, bbox_observer=observer)
        save_predictions(output / f"rank-{rank}.pt", {"rows": observer.rows, "batches": observer.batches})
        dist.barrier()
        if rank == 0:
            baseline, candidate, selections = merge_predictions(output, binding)
            report = score_predictions(baseline, candidate, COCO(str(validation_path)), visible,
                                       manifest["evaluation"], binding["archived_run"], official)
            report.update(
                formal=False, optimizer_updates=0, unique_images=len(selections),
                forwards=sum(shard["batches"] for shard in runtime["rank_shards"].values()),
                preflight_sha256=PREFLIGHT_SHA256, manifest_sha256=binding["manifest"]["sha256"],
                model_source_commit=binding["source"]["commit"], checkpoint_sha256=binding["checkpoint"]["sha256"],
                runner_commit=subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                                       text=True).strip(),
                fallback_images=sum(row["fallback"] for row in selections.values()),
                replaced_queries=sum(row["changed"] for row in selections.values()),
                rank_prediction_sha256={str(i): file_sha256(output / f"rank-{i}.pt") for i in range(2)},
            )
            write_json(output / "comparison.json", report)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
