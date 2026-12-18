"""Evaluate the locked M Task 2 recovery rule with the frozen Task 1 teacher."""

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "models/ops"), str(ROOT)]

from pycocotools.coco import COCO
import torch
import torch.distributed as dist

from models.graph_local.distillation import select_distillation_queries
from models.owod_benchmark_eval import evaluate_author_benchmark
from tools.owod.protocol import file_sha256, read_json
from tools.owod.diagnostics.reevaluate_m_task1_locked_unknown import (
    PREDICTION_FIELDS,
    UNKNOWN_LABEL,
    merge_predictions,
    save_predictions,
    verify_runtime,
)
from tools.owod.screening_data import write_json
from util.box_ops import box_cxcywh_to_xyxy, box_iou


PLAN_SHA256 = "0863813764794a3bdbd6c60fa760a293bd69ad62a28caaa8d9ecc61c99388352"
STUDENT_FIELDS = ("pred_boxes", "pred_logits", "pred_objectness", "pred_novelty")
TEACHER_FIELDS = ("pred_boxes", "pred_logits")
PROTECTED_METRICS = ("current_ap50", "u_recall", "unknown_gt", "unknown_predictions", "unknown_precision")


def teacher_recovery(student, teacher, previous, native_unknown_queries, rule):
    student_probabilities = student["pred_logits"][0].index_select(-1, previous).sigmoid()
    teacher_probabilities = teacher["pred_logits"][:, :, previous].sigmoid()
    selected = select_distillation_queries(
        teacher_probabilities.amax(-1), rule["teacher_score_threshold"], rule["teacher_limit"]
    )[0].nonzero(as_tuple=True)[0]
    if not selected.numel():
        return student_probabilities, selected

    boxes = box_cxcywh_to_xyxy(student["pred_boxes"][0])
    teacher_boxes = box_cxcywh_to_xyxy(teacher["pred_boxes"][0, selected])
    overlaps = box_iou(boxes, teacher_boxes)[0]
    iou, teacher_index = overlaps.max(1)
    student_index = torch.arange(len(boxes), device=boxes.device)
    matching = (iou > rule["min_bidirectional_iou_strict"]) & (overlaps.argmax(0)[teacher_index] == student_index)
    transferred = teacher_probabilities[0, selected[teacher_index]]
    agrees = student_probabilities.argmax(-1) == transferred.argmax(-1)
    recovered = student_index[matching & agrees & torch.isin(student_index, native_unknown_queries)]
    student_probabilities[recovered] = transferred[recovered]
    return student_probabilities, recovered


def select_recovered_previous(student, teacher, size, previous, canonical, indexed, probabilities, categories, rule):
    count = previous.numel()
    if (indexed["labels"].numel() != rule["previous_budget"]
            or not torch.equal(categories[:count], previous) or int(categories[-1]) != UNKNOWN_LABEL):
        raise RuntimeError("Expected the locked focal Top-50 and author class order")
    if any(not torch.equal(indexed[key], canonical[key]) for key in PREDICTION_FIELDS):
        raise RuntimeError("Indexed and native batch postprocessing differ")

    top_indices = indexed["top_indices"]
    unknown = top_indices[indexed["labels"] == UNKNOWN_LABEL] // categories.numel()
    adjusted, recovered = teacher_recovery(student, teacher, previous, unknown, rule)
    native = {key: canonical[key] for key in PREDICTION_FIELDS}
    candidate = {key: value.clone() for key, value in native.items()}
    previous_slots = torch.isin(native["labels"], previous)
    previous_top = top_indices[previous_slots]
    original = (previous_top // categories.numel()) * count + previous_top % categories.numel()
    native_previous = probabilities[:, :count]
    scores = native_previous.flatten()
    objectness = student["pred_objectness"][0].sigmoid()
    ranking = native_previous.clone()
    ranking[recovered] = adjusted[recovered] * objectness[recovered, None]
    ranking = ranking.flatten()
    if not torch.equal(scores[original], native["scores"][previous_slots]):
        raise RuntimeError("Native previous-class scores differ from the focal ranking")

    chosen = original if torch.equal(ranking, scores) else ranking.topk(original.numel()).indices
    if torch.equal(original.sort().values, chosen.sort().values):
        chosen = original
    else:
        chosen = chosen[scores[chosen].sort(descending=True, stable=True).indices]
        height, width = size.unbind()
        boxes = box_cxcywh_to_xyxy(student["pred_boxes"][0]) * torch.stack((width, height, width, height))
        candidate["boxes"][previous_slots] = boxes[chosen // count]
        candidate["labels"][previous_slots] = categories[chosen % count]

    rescored = torch.isin(chosen // count, recovered)
    candidate["scores"][previous_slots] = torch.where(rescored, ranking[chosen], scores[chosen])
    if (not torch.equal(previous_slots, torch.isin(candidate["labels"], previous))
            or any(not torch.equal(native[key][~previous_slots], candidate[key][~previous_slots])
                   for key in PREDICTION_FIELDS)):
        raise RuntimeError("A current-class or unknown output changed")
    receipt = {"recovered_queries": recovered.numel(), "new_previous_slots": int((~torch.isin(chosen, original)).sum()),
               "rescored_previous_slots": int((candidate["scores"][previous_slots] != scores[chosen]).sum())}
    return native, candidate, receipt


class TeacherObserver:
    student_fields = STUDENT_FIELDS

    def __init__(self, previous, rule):
        self.previous = previous
        self.rule = rule
        self.teacher = None
        self.rows = []
        self.batches = 0

    def bind(self, teacher):
        if teacher is None or teacher.training or any(parameter.requires_grad for parameter in teacher.parameters()):
            raise RuntimeError("The archived frozen previous-stage teacher is required")
        self.teacher = teacher
        return self

    def capture_image(self, student, teacher, size, previous, canonical, indexed, probabilities, categories, unknown):
        return select_recovered_previous(
            student, teacher, size, previous, canonical, indexed, probabilities, categories, self.rule
        )

    def __call__(self, postprocessor, outputs, sizes, targets, results, *, samples):
        if postprocessor.scoring != "focal":
            raise RuntimeError("The registered focal postprocessor is required")
        teacher_outputs = self.teacher(samples)
        previous = torch.as_tensor(self.previous, device=sizes.device)
        indexed = postprocessor(outputs, sizes, include_top_indices=True)
        probabilities, categories, unknown = postprocessor.candidate_scores(outputs)
        for index, (size, target, canonical, row) in enumerate(zip(sizes, targets, results, indexed, strict=True)):
            student = {key: outputs[key][index:index + 1] for key in self.student_fields}
            teacher = {key: teacher_outputs[key][index:index + 1] for key in TEACHER_FIELDS}
            native, candidate, receipt = self.capture_image(
                student, teacher, size, previous, canonical, row, probabilities[index], categories, unknown[index]
            )
            self.rows.append((
                int(target["image_id"]),
                {key: value.detach().cpu() for key, value in native.items()},
                {key: value.detach().cpu() for key, value in candidate.items()},
                receipt,
            ))
        self.batches += 1


def bind_inputs(plan_path, runtime_path, benchmark_root):
    if file_sha256(plan_path) != PLAN_SHA256:
        raise ValueError("The registered teacher evaluation plan has changed")
    plan = read_json(plan_path)
    if file_sha256(runtime_path) != plan["runtime_reference"]["sha256"]:
        raise ValueError("The registered two-rank runtime binding has changed")
    binding = read_json(runtime_path)
    base = plan["model_commit"]
    subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor", plan["base_commit"], "HEAD"], check=True)
    subprocess.run(["git", "-C", str(ROOT), "diff", "--exit-code", base, "--", "models", "datasets", "util",
                    "tools/owod/strict_setting.py", "tools/owod/protocol.py", "tools/owod/gnn_calibration.py"], check=True)

    inputs = plan["inputs"]
    manifest_path = ROOT / binding["manifest"]["path"]
    validation = ROOT / inputs["author_validation"]
    student = benchmark_root / inputs["student_path"]
    teacher = benchmark_root / inputs["teacher_path"]
    benchmark = benchmark_root / "m-owodb/seed_42/benchmark_plan.json"
    hashes = {
        manifest_path: inputs["manifest_sha256"],
        validation: inputs["author_validation_sha256"],
        student: inputs["student_sha256"],
        teacher: inputs["teacher_sha256"],
        student.parent / "run_config.json": inputs["student_config_sha256"],
        benchmark: inputs["benchmark_plan_sha256"],
    }
    for path, expected in hashes.items():
        if file_sha256(path) != expected:
            raise ValueError(f"Registered input changed: {path}")
    manifest = read_json(manifest_path)
    specification = manifest["evaluation"]
    if (manifest["schema_version"] != 3 or manifest["protocol"] != plan["protocol"]
            or len(specification["image_source_ids"]) != inputs["author_rows"]
            or len(set(specification["image_source_ids"])) != inputs["unique_images"]):
        raise ValueError("Expected the original M-OWODB author endpoint")
    run = next(record for record in read_json(benchmark)["runs"]
               if record["stage"] == plan["stage"] and record["phase"] == plan["phase"])
    return plan, binding, manifest, validation, student, teacher, run["command"]


def evaluation_arguments(parser, command, student, teacher, output, plan):
    entry = command.index(str(ROOT / "main.py"))
    args = parser.parse_args([
        *command[entry + 1:], "--eval", "--resume", str(student), "--pretrained", str(teacher),
        "--output_dir", str(output),
    ])
    runtime = plan["runtime"]
    if (args.seed != runtime["seed"] or args.batch_size != runtime["batch_per_rank"]
            or args.num_workers != runtime["workers_per_rank"] or args.owod_stage != plan["stage"]
            or args.owod_phase != plan["phase"] or not args.owod_discovery or args.cache_mode
            or args.discovery_scoring != "focal"):
        raise ValueError("Evaluation arguments differ from the registered Task 2 runtime")
    return args


def score_predictions(native, recovered, coco, previous, current, specification, plan, official):
    visible = previous + current
    native_metrics = evaluate_author_benchmark(native, coco, visible, previous, current, specification)
    expected = plan["expected_native_metrics"]
    gate = plan["fixed_gate"]
    if any(native_metrics[key] != official[f"owod_{key}"] for key in expected):
        raise RuntimeError("Merged native scores differ from the official evaluation loop")
    reproduction = {
        key: native_metrics[key] == value if key in gate["native_exact_counts"]
        else abs(native_metrics[key] - value) <= gate["native_float_absolute_tolerance"]
        for key, value in expected.items()
    }
    report = {"native": native_metrics, "expected_native": expected, "native_reproduction": reproduction,
              "native_reproduced": all(reproduction.values()), "candidate_scored": False, "passed": False}
    if not report["native_reproduced"]:
        return report

    recovered_metrics = evaluate_author_benchmark(recovered, coco, visible, previous, current, specification)
    if any(recovered_metrics[key] != native_metrics[key] for key in PROTECTED_METRICS):
        raise RuntimeError("Protected current-class or unknown metrics changed")
    deltas = {key: recovered_metrics[key] - native_metrics[key] for key in native_metrics}
    paired = {
        "previous_ap50": deltas["previous_ap50"] >= gate["min_previous_ap50_gain_inclusive"],
        "known_ap50": deltas["known_ap50"] > 0,
        "wi": deltas["wi"] <= 0,
        "a_ose": deltas["a_ose"] <= 0,
    }
    return dict(report, recovered=recovered_metrics, deltas=deltas, paired=paired,
                candidate_scored=True, passed=all(paired.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--runtime-binding", required=True, type=Path)
    parser.add_argument("--benchmark-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    options = parser.parse_args()
    from main import get_args_parser, main as evaluate

    root, output = options.benchmark_root.resolve(), options.output.resolve()
    if not output.is_relative_to(ROOT / "output") or output.is_relative_to(root):
        raise ValueError("Use a separate output directory under the repository's output directory")
    plan, binding, manifest, validation, student, teacher, command = bind_inputs(
        options.plan, options.runtime_binding, root
    )
    rank = verify_runtime(binding["runtime"])
    if rank == 0:
        output.mkdir(parents=True, exist_ok=False)
    previous, current = (stage["classes"] for stage in manifest["stages"][:2])
    args = evaluation_arguments(argparse.ArgumentParser(parents=[get_args_parser()]), command, student, teacher, output, plan)
    observer = TeacherObserver(previous, plan["locked_rule"])
    try:
        official = evaluate(args, bbox_observer_factory=observer.bind)
        save_predictions(output / f"rank-{rank}.pt", {"rows": observer.rows, "batches": observer.batches})
        dist.barrier()
        if rank == 0:
            native, recovered, receipts = merge_predictions(output, binding)
            report = score_predictions(native, recovered, COCO(str(validation)), previous, current,
                                       manifest["evaluation"], plan, official)
            report.update(
                plan_sha256=PLAN_SHA256, runtime_binding_sha256=plan["runtime_reference"]["sha256"],
                epoch=plan["epoch_zero_based"], unique_images=len(native), optimizer_updates=0,
                student_forwards=plan["forward_budget"]["student_batch_forwards"],
                teacher_forwards=plan["forward_budget"]["teacher_batch_forwards"],
                student_sha256=plan["inputs"]["student_sha256"], teacher_sha256=plan["inputs"]["teacher_sha256"],
                manifest_sha256=plan["inputs"]["manifest_sha256"], model_source_commit=plan["model_commit"],
                runner_commit=subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
                formal_chain_result=False, exact_current_unknown_outputs=True,
                recovery_counts={key: sum(row[key] for row in receipts.values()) for key in next(iter(receipts.values()))},
                rank_prediction_sha256={str(i): file_sha256(output / f"rank-{i}.pt") for i in range(2)},
            )
            write_json(output / "comparison.json", report)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
