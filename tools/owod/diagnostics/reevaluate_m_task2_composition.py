"""Evaluate the locked M Task 2 teacher and unknown selector together."""

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "models/ops"), str(ROOT)]

from pycocotools.coco import COCO
import torch
import torch.distributed as dist

from models.owod_benchmark_eval import evaluate_author_benchmark
from tools.owod.protocol import file_sha256, read_json
from tools.owod.diagnostics.reevaluate_m_task1_locked_unknown import (
    PREDICTION_FIELDS,
    UNKNOWN_LABEL,
    merge_predictions,
    save_predictions,
    select_from_native,
    verify_runtime,
    weighted_duplicates,
)
from tools.owod.diagnostics.reevaluate_m_task2_frozen_teacher import (
    TeacherObserver,
    bind_inputs,
    evaluation_arguments,
    score_predictions,
)
from tools.owod.screening_data import write_json


PLAN_SHA256 = "ae2d382dce6b94a56c421105f47f987f2ec9a8f1dfcf6ce4ea9962ed13517e31"


def overlay_unknown(native, teacher, replacement):
    """Keep the teacher's known detections and fill its original unknown slots."""
    mask = native["labels"] == UNKNOWN_LABEL
    if not torch.equal(mask, teacher["labels"] == UNKNOWN_LABEL):
        raise RuntimeError("Teacher prediction changed the unknown slots")
    if not torch.equal(replacement["labels"], native["labels"]):
        raise RuntimeError("The locked selector changed the native labels")
    if any(not torch.equal(teacher[key][mask], native[key][mask]) for key in PREDICTION_FIELDS):
        raise RuntimeError("Teacher prediction changed the native unknown outputs")

    combined = dict(teacher)
    for key in ("scores", "boxes"):
        combined[key] = teacher[key].clone()
        combined[key][mask] = replacement[key][mask]
    return combined


class CompositionObserver(TeacherObserver):
    student_fields = (*TeacherObserver.student_fields, "geometry_quality")

    def __init__(self, previous, current, rule):
        super().__init__(previous, rule)
        self.visible = previous + current

    def capture_image(self, student, teacher, size, previous, canonical, indexed, probabilities, categories, unknown):
        _, recovered, receipt = super().capture_image(
            student, teacher, size, previous, canonical, indexed, probabilities, categories, unknown
        )
        native, replacement, selection = select_from_native(
            student, size, self.visible, canonical, indexed, probabilities, categories, unknown
        )
        recovered = {key: value.detach().cpu() for key, value in recovered.items()}
        receipt["combined"] = overlay_unknown(native, recovered, replacement)
        receipt["unknown_selection"] = selection
        return native, recovered, receipt


def verify_reference(rows, batches, reference_path, expected):
    if file_sha256(reference_path) != expected["prediction_sha256"]:
        raise RuntimeError(f"Archived teacher rank file changed: {reference_path}")
    archived = torch.load(reference_path, map_location="cpu", weights_only=True)
    if len(rows) != len(archived["rows"]) or batches != archived["batches"]:
        raise RuntimeError("Archived teacher batch coverage differs")
    for (image, native, recovered, receipt), (expected_image, first, second, old_receipt) in zip(
        rows, archived["rows"], strict=True
    ):
        if (image != expected_image or any(receipt[key] != value for key, value in old_receipt.items())
                or any(not torch.equal(observed[key], reference[key])
                       for observed, reference in ((native, first), (recovered, second)) for key in PREDICTION_FIELDS)):
            raise RuntimeError(f"Native or teacher prediction differs from the archived rank at image {image}")


def score_composition(report, recovered, combined, coco, previous, current, specification, locked):
    teacher_verified = (report["passed"] and report["recovered"] == locked["expected_teacher"]
                        and report["native"] == locked["expected_native"])
    report.update(teacher_reproduced=teacher_verified, combined_scored=False, combined_passed=False)
    if not teacher_verified:
        return report

    visible = previous + current
    metrics = {}
    matches = {}
    duplicate_counts = {}
    for name, predictions in (("teacher", recovered), ("combined", combined)):
        metrics[name] = evaluate_author_benchmark(
            predictions, coco, visible, previous, current, specification, include_matched_ids=True
        )
        matches[name] = metrics[name].pop("matched_annotation_ids")
        duplicate_counts[name], assigned = weighted_duplicates(predictions, coco, set(visible), specification)
        if assigned != matches[name][-1]:
            raise RuntimeError(f"Duplicate attribution differs from the author scorer for {name}")

    teacher, candidate = metrics["teacher"], metrics["combined"]
    if teacher != report["recovered"]:
        raise RuntimeError("Teacher scoring differs from the reproduced reference")
    improvements = {"u_recall", "unknown_precision", "h_score"}
    protected = (all(candidate[key] == value for key, value in teacher.items() if key not in improvements)
                 and all(matches["teacher"][label] == matches["combined"][label] for label in visible))
    paired = {
        "known_and_open_error_metrics_protected": protected,
        "u_recall": candidate["u_recall"] > teacher["u_recall"],
        "precision": candidate["unknown_precision"] > teacher["unknown_precision"],
        "duplicates": duplicate_counts["combined"] <= duplicate_counts["teacher"],
    }
    return dict(report, combined=candidate, combined_scored=True, combined_passed=all(paired.values()),
                combined_paired=paired, duplicates=duplicate_counts,
                combined_deltas={key: candidate[key] - value for key, value in teacher.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--composition-plan", required=True, type=Path)
    parser.add_argument("--teacher-plan", required=True, type=Path)
    parser.add_argument("--teacher-reference", required=True, type=Path)
    parser.add_argument("--runtime-binding", required=True, type=Path)
    parser.add_argument("--benchmark-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    options = parser.parse_args()
    from main import get_args_parser, main as evaluate

    root = options.benchmark_root.resolve()
    output = options.output.resolve()
    reference = options.teacher_reference.resolve()
    if (not output.is_relative_to(ROOT / "output") or output.is_relative_to(root)
            or output.is_relative_to(reference.parent)):
        raise ValueError("Use a separate output directory under the repository's output directory")
    if file_sha256(options.composition_plan) != PLAN_SHA256:
        raise ValueError("The registered composition plan has changed")
    locked = read_json(options.composition_plan)
    inputs = locked["inputs"]
    if file_sha256(reference / "comparison.json") != inputs["teacher_comparison_sha256"]:
        raise ValueError("The registered teacher comparison has changed")
    subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor", locked["base_commit"], "HEAD"], check=True)
    plan, binding, manifest, validation, student, teacher, command = bind_inputs(
        options.teacher_plan, options.runtime_binding, root
    )
    rank = verify_runtime(binding["runtime"])
    reference_shard = inputs["teacher_rank_shards"][str(rank)]
    reference_path = reference / f"rank-{rank}.pt"
    if file_sha256(reference_path) != reference_shard["prediction_sha256"]:
        raise ValueError(f"Registered teacher rank file changed: {reference_path}")
    if rank == 0:
        output.mkdir(parents=True, exist_ok=False)
    previous, current = (stage["classes"] for stage in manifest["stages"][:2])
    args = evaluation_arguments(argparse.ArgumentParser(parents=[get_args_parser()]), command, student, teacher, output, plan)
    observer = CompositionObserver(previous, current, plan["locked_rule"])
    try:
        official = evaluate(args, bbox_observer_factory=observer.bind)
        save_predictions(output / f"rank-{rank}.pt", {"rows": observer.rows, "batches": observer.batches})
        verify_reference(observer.rows, observer.batches, reference_path, reference_shard)
        dist.barrier()
        if rank == 0:
            native, recovered, receipts = merge_predictions(output, binding)
            combined = {image: receipt["combined"] for image, receipt in receipts.items()}
            coco = COCO(str(validation))
            spec = manifest["evaluation"]
            report = score_predictions(native, recovered, coco, previous, current, spec, plan, official)
            report = score_composition(report, recovered, combined, coco, previous, current, spec, locked)
            report.update(
                plan_sha256=PLAN_SHA256, teacher_plan_sha256=inputs["teacher_delivery_plan_sha256"],
                runtime_binding_sha256=inputs["runtime_binding_sha256"], manifest_sha256=inputs["manifest_sha256"],
                student_sha256=inputs["student_sha256"], teacher_sha256=inputs["teacher_sha256"],
                epoch=locked["epoch_zero_based"], unique_images=len(native), optimizer_updates=0,
                student_forwards=locked["forward_budget"]["student_batches"],
                teacher_forwards=locked["forward_budget"]["teacher_batches"],
                model_source_commit=locked["model_commit"],
                runner_commit=subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
                formal_chain_result=False, archived_native_and_teacher_rank_outputs_exact=True,
                fallback_images=sum(receipt["unknown_selection"]["fallback"] for receipt in receipts.values()),
                replaced_queries=sum(receipt["unknown_selection"]["changed"] for receipt in receipts.values()),
                rank_prediction_sha256={str(i): file_sha256(output / f"rank-{i}.pt") for i in range(2)},
            )
            write_json(output / "comparison.json", report)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
