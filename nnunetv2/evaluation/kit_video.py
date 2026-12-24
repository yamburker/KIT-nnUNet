"""Predict and evaluate complete test/train/validation videos with nnU-Net.

By default, evaluate imagesTs/labelsTs. Use --eval-train (or --split train)
with --splits-file to evaluate only the selected fold's training cases from
imagesTr/labelsTr. --split val evaluates the matching held-out cases.
Use --train-dataset-root for train/val and --test-dataset-root for test.
Only the selected split's directory is required or accessed. --dataset-root
remains available as a backwards-compatible fallback for either mode.

For every selected case, this script:
1. preprocesses the raw video with the trained nnU-Net plans;
2. predicts all frames with nnU-Net sliding-window inference;
3. restores the prediction to the original NIfTI space;
4. computes Dice/IoU and per-frame 2D needle clDice against the raw labels;
5. optionally saves the restored segmentation.

Full-volume metrics include every frame, regardless of --needle-presence-only
and --empty-frame-policy. A class with both prediction and reference empty in
an entire video is excluded from that class's volume-macro average.

There is no anatomical classification head or classification metadata.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run segmentation-only nnU-Net prediction and Dice/IoU/needle clDice "
            "evaluation on complete test, training, or validation videos."
        )
    )
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help=(
            "Training output folder containing plans.json, dataset.json "
            "and fold_X. Do not provide fold_X itself."
        ),
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help=(
            "Legacy fallback raw dataset directory. Prefer --train-dataset-root "
            "for train/val or --test-dataset-root for test."
        ),
    )
    parser.add_argument(
        "--train-dataset-root",
        type=Path,
        default=None,
        help=(
            "Raw training dataset containing imagesTr and labelsTr. Used only "
            "for train/val; overrides --dataset-root in those modes."
        ),
    )
    parser.add_argument(
        "--test-dataset-root",
        type=Path,
        default=None,
        help=(
            "Raw test dataset containing imagesTs and labelsTs. Used only for "
            "test; overrides --dataset-root in test mode."
        ),
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=0,
        help="Fold used for inference. Default: 0.",
    )
    parser.add_argument(
        "--checkpoint",
        default="checkpoint_best.pth",
        help="Checkpoint filename inside fold_X.",
    )
    split_group = parser.add_mutually_exclusive_group()
    split_group.add_argument(
        "--split",
        choices=("test", "train", "val"),
        help="Evaluation subset. Default: test. train/val require --splits-file.",
    )
    split_group.add_argument(
        "--eval-train",
        dest="split",
        action="store_const",
        const="train",
        help="Shortcut for --split train; requires --splits-file.",
    )
    split_group.add_argument(
        "--eval-test",
        dest="split",
        action="store_const",
        const="test",
        help="Shortcut for --split test; evaluates only the test dataset.",
    )
    parser.set_defaults(split="test")
    parser.add_argument(
        "--splits-file",
        type=Path,
        default=None,
        help="Exact splits_final.json used for training. Required for train/val.",
    )
    parser.add_argument(
        "--step-size",
        type=float,
        default=0.5,
        help="nnU-Net sliding-window step size. Default: 0.5.",
    )
    parser.add_argument(
        "--disable-tta",
        action="store_true",
        help="Disable inference-time spatial mirroring.",
    )
    parser.add_argument(
        "--empty-frame-policy",
        choices=("ignore", "one", "zero"),
        default="ignore",
        help=(
            "Metric assigned when prediction and reference are both empty "
            "for one class in one frame. Default: ignore. Does not change "
            "full-volume metrics."
        ),
    )
    parser.add_argument(
        "--needle-presence-only",
        action="store_true",
        help=(
            "Evaluate needle Dice/IoU/clDice only on frames containing reference "
            "needle pixels for frame-based averages. Full-volume metrics "
            "always include every frame and its false positives."
        ),
    )
    parser.add_argument(
        "--lesion-label-id",
        type=int,
        default=None,
        help=(
            "Optional lesion mask value. Must be provided together with "
            "--needle-label-id."
        ),
    )
    parser.add_argument(
        "--needle-label-id",
        type=int,
        default=None,
        help=(
            "Optional needle mask value. Must be provided together with "
            "--lesion-label-id."
        ),
    )
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda",
    )
    parser.add_argument(
        "--save-segmentations",
        action="store_true",
        help="Save predictions restored to the original NIfTI space.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output folder. Default: "
            "<model>/fold_X/<split>_video_segmentation."
        ),
    )
    parser.add_argument("--cohort", choices=("Internal", "External"), default="Internal")
    parser.add_argument("--method-name", default=None,
                        help="Plain-text method name recorded in table outputs.")
    parser.add_argument("--table-aggregation", choices=("frame_macro", "video_macro"),
                        default="video_macro",
                        help="LaTeX row aggregation; both choices are saved in the CSV.")
    parser.add_argument("--std-ddof", type=int, choices=(0, 1), default=0,
                        help="0: population SD (original convention); 1: sample SD.")
    parser.add_argument("--predictions-dir", type=Path, default=None,
                        help="Evaluate existing case_id.nii.gz masks on CPU without inference.")
    args = parser.parse_args(argv)
    if args.fold < 0:
        parser.error("--fold must be a non-negative integer")
    if args.split != "test" and args.splits_file is None:
        parser.error("--split train/val (including --eval-train) requires --splits-file")
    if args.split == "test" and args.splits_file is not None:
        parser.error("--splits-file is only used with --split train/val or --eval-train")
    selected_root = (
        args.test_dataset_root if args.split == "test" else args.train_dataset_root
    )
    if selected_root is not None:
        args.dataset_root = selected_root
    if args.dataset_root is None:
        root_option = "--test-dataset-root" if args.split == "test" else "--train-dataset-root"
        parser.error(f"{args.split} evaluation requires {root_option} (or --dataset-root)")
    if args.cohort == "External" and args.split != "test":
        parser.error("External data must use --split test")
    if args.predictions_dir is not None and args.save_segmentations:
        parser.error("--predictions-dir cannot be combined with --save-segmentations")
    return args


def validate_model_folder(
    model_folder: Path,
    fold: int,
    checkpoint_name: str,
) -> None:
    required_paths = (
        model_folder / "plans.json",
        model_folder / "dataset.json",
        model_folder / f"fold_{fold}" / checkpoint_name,
    )
    for path in required_paths:
        if not path.is_file():
            raise FileNotFoundError(path)


def discover_cases(
    images_folder: Path,
    file_ending: str,
    num_channels: int,
) -> dict[str, list[str]]:
    """Group nnU-Net channel files into ordered cases."""

    pattern = re.compile(
        rf"^(.+)_([0-9]{{4}}){re.escape(file_ending)}$"
    )
    grouped: dict[str, dict[int, str]] = {}
    for path in images_folder.glob(f"*{file_ending}"):
        match = pattern.fullmatch(path.name)
        if match is None:
            raise ValueError(
                f"Invalid nnU-Net image filename: {path.name}"
            )
        case_id = match.group(1)
        channel_id = int(match.group(2))
        if channel_id in grouped.setdefault(case_id, {}):
            raise ValueError(
                f"{case_id}: duplicate channel {channel_id:04d}"
            )
        grouped[case_id][channel_id] = str(path)

    expected_channels = list(range(num_channels))
    cases: dict[str, list[str]] = {}
    for case_id, channels in sorted(grouped.items()):
        found_channels = sorted(channels)
        if found_channels != expected_channels:
            raise ValueError(
                f"{case_id}: expected channels {expected_channels}, "
                f"found {found_channels}"
            )
        cases[case_id] = [
            channels[channel_id] for channel_id in expected_channels
        ]

    if not cases:
        raise RuntimeError(f"No cases found in {images_folder}")
    return cases


def select_split_cases(
    cases: dict[str, list[str]],
    split: str,
    fold: int,
    splits_file: Path | None,
) -> dict[str, list[str]]:
    """Use exact case IDs from the training split; never fall back to all imagesTr."""
    if split == "test":
        return cases
    if split not in ("train", "val"):
        raise ValueError(f"Unsupported split: {split}")
    if splits_file is None:
        raise ValueError("A splits_final.json path is required for train/val")
    with splits_file.open(encoding="utf-8-sig") as file:
        splits = json.load(file)
    if not isinstance(splits, list) or not 0 <= fold < len(splits):
        raise ValueError(f"Fold {fold} is not present in {splits_file}")
    entry = splits[fold]
    if not isinstance(entry, dict):
        raise ValueError(f"Fold {fold} must contain train and val case lists")
    validated: dict[str, list[str]] = {}
    for name in ("train", "val"):
        ids = entry.get(name)
        if not isinstance(ids, list) or any(
            not isinstance(case_id, str) or not case_id.strip()
            or "/" in case_id or "\\" in case_id
            for case_id in ids
        ):
            raise ValueError(f"Fold {fold} {name} must be a list of valid case IDs")
        if len(ids) != len(set(ids)):
            raise ValueError(f"Fold {fold} {name} contains duplicate case IDs")
        validated[name] = ids
    overlap = set(validated["train"]) & set(validated["val"])
    if overlap:
        raise ValueError(f"Train/val case IDs overlap: {sorted(overlap)[:10]}")
    selected_ids = validated[split]
    if not selected_ids:
        raise ValueError(f"Fold {fold} has no {split} cases")
    missing = sorted(set(selected_ids) - cases.keys())
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} selected {split} cases are missing from imagesTr: "
            f"{missing[:10]}"
        )
    return {case_id: cases[case_id] for case_id in sorted(selected_ids)}


def segmentation_labels(
    dataset_json: dict[str, Any],
    lesion_label_id: int | None,
    needle_label_id: int | None,
) -> list[tuple[str, int]]:
    """Resolve foreground labels from arguments or trained dataset.json."""

    explicit_ids = (lesion_label_id, needle_label_id)
    if any(value is not None for value in explicit_ids):
        if not all(value is not None for value in explicit_ids):
            raise ValueError(
                "--lesion-label-id and --needle-label-id must be "
                "provided together"
            )
        if lesion_label_id == needle_label_id:
            raise ValueError(
                "Lesion and needle label IDs must be different"
            )
        if lesion_label_id <= 0 or needle_label_id <= 0:
            raise ValueError(
                "Foreground label IDs must be greater than zero"
            )
        return [
            ("lesion", int(lesion_label_id)),
            ("needle", int(needle_label_id)),
        ]

    labels: list[tuple[str, int]] = []
    for name, value in dataset_json["labels"].items():
        if str(name).casefold() in ("background", "ignore"):
            continue
        if isinstance(value, (list, tuple)):
            raise NotImplementedError(
                "Region-based segmentation labels are not supported"
            )
        class_id = int(value)
        if class_id != 0:
            labels.append((str(name), class_id))

    labels.sort(key=lambda item: item[1])
    if not labels:
        raise ValueError(
            "No foreground segmentation labels found in dataset.json"
        )
    return labels


def empty_metric_value(policy: str) -> float:
    if policy == "ignore":
        return float("nan")
    return 1.0 if policy == "one" else 0.0


def frame_overlap_metrics(
    prediction: np.ndarray,
    reference: np.ndarray,
    class_id: int,
    empty_policy: str,
    require_reference_presence: bool = False,
    ignore_label: int | None = None,
) -> tuple[float, float]:
    """Calculate Dice and IoU for one frame and one class."""

    valid = reference >= 0
    if ignore_label is not None:
        valid &= reference != ignore_label
    if not valid.any():
        return float("nan"), float("nan")
    predicted = (prediction == class_id) & valid
    target = (reference == class_id) & valid

    predicted_count = int(predicted.sum())
    target_count = int(target.sum())
    if require_reference_presence and target_count == 0:
        return float("nan"), float("nan")

    intersection = int(np.logical_and(predicted, target).sum())
    denominator = predicted_count + target_count
    union = denominator - intersection
    if denominator == 0:
        value = empty_metric_value(empty_policy)
        return value, value

    dice = 2.0 * intersection / denominator
    iou = intersection / union
    return float(dice), float(iou)


def frame_cldice(
    prediction: np.ndarray,
    reference: np.ndarray,
    class_id: int,
    empty_policy: str = "ignore",
    require_reference_presence: bool = False,
    ignore_label: int | None = None,
) -> float:
    """Hard clDice with 2D Zhang skeletons, never a 3D skeleton across time.

    Reference: https://github.com/jocpae/clDice/tree/master/cldice_metric
    Both-empty follows the declared Dice/IoU policy; one-sided empty is zero.
    """
    from skimage.morphology import skeletonize
    if prediction.ndim != 2 or reference.ndim != 2 or prediction.shape != reference.shape:
        raise ValueError("clDice requires matching 2D frames, not a [T,H,W] stack")
    valid = reference >= 0
    if ignore_label is not None:
        valid &= reference != ignore_label
    if not valid.any():
        return float("nan")
    pred = (prediction == class_id) & valid
    target = (reference == class_id) & valid
    p_count, t_count = int(pred.sum()), int(target.sum())
    if require_reference_presence and t_count == 0:
        return float("nan")
    if p_count == 0 and t_count == 0:
        return empty_metric_value(empty_policy)
    if p_count == 0 or t_count == 0:
        return 0.0
    sp = skeletonize(np.ascontiguousarray(pred), method="zhang")
    st = skeletonize(np.ascontiguousarray(target), method="zhang")
    sp_count, st_count = int(sp.sum()), int(st.sum())
    if not sp_count or not st_count:
        raise ValueError("Nonempty 2D mask unexpectedly has an empty skeleton")
    precision = float(np.count_nonzero(sp & target)) / sp_count
    sensitivity = float(np.count_nonzero(st & pred)) / st_count
    return (2.0 * precision * sensitivity / (precision + sensitivity)
            if precision + sensitivity > 0 else 0.0)


def paper_label_names(labels: list[tuple[str, int]]) -> tuple[str, str]:
    lesion = [n for n, _ in labels if n.casefold() in ("lesion", "tumor", "tumour")]
    needle = [n for n, _ in labels if n.casefold() == "needle"]
    if len(lesion) != 1 or len(needle) != 1:
        raise ValueError(
            "Cannot identify lesion/needle. Provide BOTH --lesion-label-id "
            "and --needle-label-id using the trained model's mapping.")
    return lesion[0], needle[0]


def validate_label_arrays(prediction, reference, case_id, allowed_ids, ignore_label):
    for name, array in (("prediction", prediction), ("reference", reference)):
        if not np.all(np.isfinite(array)) or not np.all(array == np.rint(array)):
            raise ValueError(f"{case_id}: {name} contains nonfinite/noninteger labels")
        values = {int(v) for v in np.unique(array)}
        if name == "reference":
            values = {v for v in values if v >= 0 and v != ignore_label}
        if values - set(allowed_ids):
            raise ValueError(f"{case_id}: unexpected {name} labels {values - set(allowed_ids)}")


def read_saved_nifti_pair(prediction_path, reference_path, case_id):
    """Read original-space masks without importing torch or nnU-Net."""
    import SimpleITK as sitk
    pred_img = sitk.ReadImage(str(prediction_path))
    ref_img = sitk.ReadImage(str(reference_path))
    if pred_img.GetDimension() != 3 or ref_img.GetDimension() != 3:
        raise ValueError(f"{case_id}: expected 3D files storing [T,H,W]")
    for getter in ("GetSize", "GetSpacing", "GetOrigin", "GetDirection"):
        a, b = getattr(pred_img, getter)(), getattr(ref_img, getter)()
        if not np.allclose(a, b, atol=1e-5, rtol=1e-5):
            raise ValueError(f"{case_id}: prediction/reference geometry differs: {getter}")
    return sitk.GetArrayFromImage(pred_img), sitk.GetArrayFromImage(ref_img)


def full_volume_metrics(
    prediction: np.ndarray,
    reference: np.ndarray,
    class_id: int,
    ignore_label: int | None = None,
) -> tuple[float, float]:
    """Compute Dice/IoU over all T,H,W pixels, not an average of frame Dice.

    False positives in frames without reference foreground still count.
    Both-empty volumes are undefined (NaN), matching nnU-Net evaluation.
    """
    return frame_overlap_metrics(
        prediction, reference, class_id, "ignore", ignore_label=ignore_label
    )


def foreground_volume_mean(per_class: dict[str, Any]) -> dict[str, float | None]:
    """Average class-wise case means; an entirely undefined class stays undefined."""
    result: dict[str, float | None] = {}
    for metric, output_name in (("dice", "Dice"), ("iou", "IoU")):
        means = [values[metric]["volume_macro"]["mean"] for values in per_class.values()]
        result[output_name] = (
            float(np.mean(means))
            if means and all(value is not None for value in means)
            else None
        )
    return result


def optional_mean(values: Iterable[float]) -> float | None:
    array = np.asarray(list(values), dtype=np.float64)
    array = array[np.isfinite(array)]
    return float(array.mean()) if array.size else None


def finite_summary(
    values: Iterable[float | None],
    ddof: int = 0,
) -> dict[str, float | int | None]:
    if ddof not in (0, 1):
        raise ValueError("ddof must be 0 or 1")
    array = np.asarray(
        [value for value in values if value is not None],
        dtype=np.float64,
    )
    array = array[np.isfinite(array)]
    if not array.size:
        return {"mean": None, "std": None, "count": 0}
    return {
        "mean": float(array.mean()),
        "std": float(array.std(ddof=ddof)) if array.size > ddof else None,
        "count": int(array.size),
    }


def format_optional_metric(value: float | None) -> str:
    return f"{value:.4f}" if value is not None else "NA"


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
    fieldnames: list[str],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def normalize_reference(
    reference: np.ndarray,
    case_id: str,
) -> np.ndarray:
    """Convert nnU-Net reader output to a label volume [T,H,W]."""

    reference = np.asarray(reference)
    if reference.ndim == 4 and reference.shape[0] == 1:
        reference = reference[0]
    if reference.ndim != 3:
        raise ValueError(
            f"{case_id}: expected reference shape [T,H,W], "
            f"found {reference.shape}"
        )
    return reference


def write_paper_table(output_folder, summary, args, lesion_name, needle_name):
    specs = [
        ("lesion_dsc", lesion_name, "dice"), ("lesion_iou", lesion_name, "iou"),
        ("needle_dsc", needle_name, "dice"), ("needle_iou", needle_name, "iou"),
        ("needle_cldice", needle_name, "cldice"),
    ]
    rows = []
    method = args.method_name or args.model.name
    for aggregation in ("frame_macro", "video_macro"):
        row = {"method": method, "cohort": args.cohort, "split": args.split,
               "aggregation": aggregation, "std_ddof": args.std_ddof,
               "empty_frame_policy": args.empty_frame_policy,
               "needle_presence_only": args.needle_presence_only}
        for key, name, metric in specs:
            stats = summary["per_class"][name][metric][aggregation]
            for part in ("mean", "std", "count"):
                row[f"{key}_{part}"] = stats[part]
            row[key] = (
                f"{stats['mean']:.4f} +/- {stats['std']:.4f}"
                if stats["mean"] is not None and stats["std"] is not None else "NA")
        rows.append(row)
    write_csv(output_folder / "table3_summary.csv", rows, list(rows[0]))
    selected = next(r for r in rows if r["aggregation"] == args.table_aggregation)
    cells = []
    for key, _, _ in specs:
        mean, sd = selected[f"{key}_mean"], selected[f"{key}_std"]
        if mean is None:
            cells.append("--")
        elif sd is None:
            cells.append("$" + f"{mean:.4f}$")
        else:
            cells.append("$" + f"{mean:.4f} " + r"\pm " + f"{sd:.4f}$")
    comment = (
        f"% Aggregation: {args.table_aggregation}; SD ddof={args.std_ddof}; scale=[0,1].\n"
        f"% Method: {method.replace(chr(10), ' ').replace(chr(13), ' ')}\n"
        "% Missing mean -> --; an undefined SD is omitted, never replaced by zero.\n")
    row_text = "& " + args.cohort + " & " + " & ".join(cells) + r" \\" + "\n"
    (output_folder / "table3_row.tex").write_text(comment + row_text, encoding="utf-8")
    print(f"\nTable III ({args.table_aggregation}, mean +/- SD, ddof={args.std_ddof}):")
    print(method + " " + row_text.strip())


def main() -> None:
    args = parse_args()
    model_folder = args.model.resolve()
    dataset_root = args.dataset_root.resolve()
    output_folder = (
        args.output.resolve()
        if args.output is not None
        else (
            model_folder
            / f"fold_{args.fold}"
            / (f"{args.split}_video_segmentation" if args.cohort == "Internal"
               else f"{args.split}_external_video_segmentation")
        )
    )

    if args.predictions_dir is None:
        validate_model_folder(model_folder, args.fold, args.checkpoint)
    if not 0 < args.step_size <= 1:
        raise ValueError("--step-size must be in (0, 1]")
    images_folder = dataset_root / ("imagesTs" if args.split == "test" else "imagesTr")
    labels_folder = dataset_root / ("labelsTs" if args.split == "test" else "labelsTr")
    if not images_folder.is_dir():
        raise FileNotFoundError(images_folder)
    if not labels_folder.is_dir():
        raise FileNotFoundError(labels_folder)
    splits_file = args.splits_file.resolve() if args.splits_file is not None else None

    # Check the split and all selected labels before loading a model onto GPU.
    with (model_folder / "dataset.json").open(encoding="utf-8") as file:
        dataset_json = json.load(file)
    file_ending = str(dataset_json["file_ending"])
    num_input_channels = len(dataset_json["channel_names"])
    cases = select_split_cases(
        discover_cases(images_folder, file_ending, num_input_channels),
        args.split, args.fold, splits_file,
    )
    missing_labels = [
        case_id for case_id in cases
        if not (labels_folder / f"{case_id}{file_ending}").is_file()
    ]
    if missing_labels:
        raise FileNotFoundError(
            f"{len(missing_labels)} selected cases are missing labels in "
            f"{labels_folder}: {missing_labels[:10]}"
        )

    foreground_labels = segmentation_labels(dataset_json, args.lesion_label_id, args.needle_label_id)
    lesion_name, needle_name = paper_label_names(foreground_labels)
    needle_id = dict(foreground_labels)[needle_name]
    ignore_label = dataset_json["labels"].get("ignore")
    if ignore_label is not None:
        ignore_label = int(ignore_label)
    allowed_ids = {0}
    for name, value in dataset_json["labels"].items():
        if name.casefold() == "ignore":
            continue
        if isinstance(value, (list, tuple)):
            raise NotImplementedError("Region-based segmentation is not supported")
        allowed_ids.add(int(value))
    if any(cid not in allowed_ids or cid == ignore_label for _, cid in foreground_labels):
        raise ValueError("Foreground IDs must match the trained dataset label mapping")
    from skimage.morphology import skeletonize
    del skeletonize
    output_folder.mkdir(parents=True, exist_ok=True)
    predictor, device = None, None
    if args.predictions_dir is not None:
        if file_ending not in (".nii", ".nii.gz"):
            raise ValueError("--predictions-dir supports restored NIfTI predictions only")
        missing = [c for c in cases if not (args.predictions_dir / f"{c}{file_ending}").is_file()]
        if missing:
            raise FileNotFoundError(f"Missing saved predictions: {missing[:10]}")
    else:
        predictor, device = initialize_predictor(args, model_folder)
    if ignore_label is not None and any(
        class_id == ignore_label for _, class_id in foreground_labels
    ):
        raise ValueError("A foreground label ID must not equal the dataset ignore label")

    print(
        "Segmentation label mapping: "
        + ", ".join(
            f"{name}={class_id}"
            for name, class_id in foreground_labels
        )
    )
    print(f"Model       : {model_folder}")
    print(f"Split       : {args.split}")
    print(f"Images      : {images_folder}")
    print(f"Labels      : {labels_folder}")
    print(f"Splits file : {splits_file}")
    print(f"Videos      : {len(cases)}")

    reader_writer = predictor.plans_manager.image_reader_writer_class() if predictor else None
    preprocessor = predictor.configuration_manager.preprocessor_class(verbose=False) if predictor else None
    segmentation_folder = output_folder / "segmentations"
    if args.save_segmentations:
        segmentation_folder.mkdir(parents=True, exist_ok=True)

    frame_rows: list[dict[str, Any]] = []
    video_rows: list[dict[str, Any]] = []

    for case_index, (case_id, image_files) in enumerate(
        cases.items(),
        start=1,
    ):
        label_path = labels_folder / f"{case_id}{file_ending}"
        if not label_path.is_file():
            raise FileNotFoundError(label_path)

        if args.predictions_dir is not None:
            prediction, reference = read_saved_nifti_pair(
                args.predictions_dir / f"{case_id}{file_ending}", label_path, case_id)
            data_properties = None
        else:
            prediction, reference, data_properties = infer_case(
                predictor, preprocessor, reader_writer, image_files, label_path, case_id)

        if prediction.shape != reference.shape:
            raise ValueError(
                f"{case_id}: prediction shape {prediction.shape} and "
                f"reference shape {reference.shape} do not match"
            )

        validate_label_arrays(prediction, reference, case_id, allowed_ids, ignore_label)
        if args.save_segmentations:
            reader_writer.write_seg(
                prediction,
                str(
                    segmentation_folder
                    / f"{case_id}{file_ending}"
                ),
                data_properties,
            )

        current_video_frames: list[dict[str, Any]] = []
        for frame_index in range(reference.shape[0]):
            frame_row: dict[str, Any] = {
                "case_id": case_id,
                "frame_index": frame_index,
            }
            for label_name, class_id in foreground_labels:
                dice, iou = frame_overlap_metrics(
                    prediction[frame_index],
                    reference[frame_index],
                    class_id,
                    args.empty_frame_policy,
                    require_reference_presence=(
                        args.needle_presence_only
                        and label_name.casefold() == "needle"
                    ),
                    ignore_label=ignore_label,
                )
                frame_row[f"dice_{label_name}"] = (
                    dice if np.isfinite(dice) else None
                )
                frame_row[f"iou_{label_name}"] = (
                    iou if np.isfinite(iou) else None
                )
            cldice = frame_cldice(
                prediction[frame_index], reference[frame_index], needle_id,
                args.empty_frame_policy, args.needle_presence_only, ignore_label)
            frame_row[f"cldice_{needle_name}"] = cldice if np.isfinite(cldice) else None
            frame_rows.append(frame_row)
            current_video_frames.append(frame_row)

        video_row: dict[str, Any] = {
            "case_id": case_id,
            "num_frames": int(reference.shape[0]),
        }
        for label_name, class_id in foreground_labels:
            dice_key = f"dice_{label_name}"
            iou_key = f"iou_{label_name}"
            valid_dice = [
                row[dice_key]
                for row in current_video_frames
                if row[dice_key] is not None
            ]
            valid_iou = [
                row[iou_key]
                for row in current_video_frames
                if row[iou_key] is not None
            ]
            video_row[f"num_evaluable_frames_{label_name}"] = len(
                valid_dice
            )
            video_row[dice_key] = optional_mean(valid_dice)
            video_row[iou_key] = optional_mean(valid_iou)
            video_row[f"std_dice_{label_name}"] = finite_summary(valid_dice, args.std_ddof)["std"]
            video_row[f"std_iou_{label_name}"] = finite_summary(valid_iou, args.std_ddof)["std"]
            volume_dice, volume_iou = full_volume_metrics(
                prediction, reference, class_id, ignore_label
            )
            video_row[f"volume_dice_{label_name}"] = (
                volume_dice if np.isfinite(volume_dice) else None
            )
            video_row[f"volume_iou_{label_name}"] = (
                volume_iou if np.isfinite(volume_iou) else None
            )
        cl_stats = finite_summary(
            (row[f"cldice_{needle_name}"] for row in current_video_frames), args.std_ddof)
        video_row[f"cldice_{needle_name}"] = cl_stats["mean"]
        video_row[f"std_cldice_{needle_name}"] = cl_stats["std"]
        video_row[f"num_evaluable_cldice_frames_{needle_name}"] = cl_stats["count"]
        video_rows.append(video_row)

        metric_text = ", ".join(
            (
                f"{name} volume Dice="
                f"{format_optional_metric(video_row[f'volume_dice_{name}'])}"
            )
            for name, _ in foreground_labels
        )
        print(
            f"[{case_index:04d}/{len(cases):04d}] "
            f"{case_id}: {metric_text}"
        )

        if device is not None and device.type == "cuda":
            import torch
            torch.cuda.empty_cache()

    summary: dict[str, Any] = {
        "run": {
            "model": str(model_folder),
            # Preserve the old field for test-mode consumers only.
            **({"test_dataset": str(dataset_root)} if args.split == "test" else {}),
            "dataset_root": str(dataset_root),
            "split": args.split,
            "splits_file": str(splits_file) if splits_file is not None else None,
            "case_ids": list(cases),
            "fold": args.fold,
            "checkpoint": args.checkpoint if args.predictions_dir is None else None,
            "step_size": args.step_size if args.predictions_dir is None else None,
            "tta_enabled": (not args.disable_tta) if args.predictions_dir is None else None,
            "empty_frame_policy": args.empty_frame_policy,
            "needle_presence_only": args.needle_presence_only,
            "cohort": args.cohort,
            "method_name": args.method_name or model_folder.name,
            "std_ddof": args.std_ddof,
            "table_aggregation": args.table_aggregation,
            "predictions_dir": str(args.predictions_dir) if args.predictions_dir else None,
            "inference_performed": args.predictions_dir is None,
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "python_version": sys.version.split()[0],
        },
        "num_videos": len(video_rows),
        "num_frames": len(frame_rows),
        "aggregation": {
            "standard_deviation": (
                f"SD over the units used for each mean, ddof={args.std_ddof}; "
                "not SEM, a confidence interval, or variation across training seeds."),
            "cldice": (
                "Hard-mask clDice, per-frame 2D Zhang skeletons; same empty-frame "
                "policy as overlap metrics. No 3D skeletonization across time."),
            "video_metric": (
                "Mean of valid frame metrics within each video."
            ),
            "video_macro": (
                "Equal-weight mean of video-level metrics."
            ),
            "frame_macro": (
                "Mean over all valid frames; longer videos have more weight."
            ),
            "volume_macro": (
                "Dice/IoU over all T,H,W pixels per video, then equal-weight "
                "mean over videos per class. Both-empty volumes are excluded; "
                "needle-presence-only and empty-frame-policy do not apply."
            ),
            "foreground_mean": (
                "Equal-weight mean of the per-class volume_macro means. "
                "Undefined if any class has no evaluable volumes."
            ),
            "ignore_label": (
                "Negative reference pixels and the dataset ignore label "
                f"({ignore_label}) are excluded."
            ),
        },
        "per_class": {},
    }

    for label_name, class_id in foreground_labels:
        summary["per_class"][label_name] = {
            "class_id": class_id,
            "dice": {
                "volume_macro": finite_summary((row[f"volume_dice_{label_name}"] for row in video_rows), args.std_ddof),
                "video_macro": finite_summary((row[f"dice_{label_name}"] for row in video_rows), args.std_ddof),
                "frame_macro": finite_summary((row[f"dice_{label_name}"] for row in frame_rows), args.std_ddof),
            },
            "iou": {
                "volume_macro": finite_summary((row[f"volume_iou_{label_name}"] for row in video_rows), args.std_ddof),
                "video_macro": finite_summary((row[f"iou_{label_name}"] for row in video_rows), args.std_ddof),
                "frame_macro": finite_summary((row[f"iou_{label_name}"] for row in frame_rows), args.std_ddof),
            },
        }

    summary["per_class"][needle_name]["cldice"] = {
        "video_macro": finite_summary((r[f"cldice_{needle_name}"] for r in video_rows), args.std_ddof),
        "frame_macro": finite_summary((r[f"cldice_{needle_name}"] for r in frame_rows), args.std_ddof),
    }
    summary["foreground_mean"] = foreground_volume_mean(summary["per_class"])

    frame_fields = [
        "case_id",
        "frame_index",
        *[
            field
            for name, _ in foreground_labels
            for field in (
                f"dice_{name}",
                f"iou_{name}",
            )
        ],
    ]
    video_fields = [
        "case_id",
        "num_frames",
        *[
            field
            for name, _ in foreground_labels
            for field in (
                f"num_evaluable_frames_{name}",
                f"dice_{name}",
                f"iou_{name}",
                f"volume_dice_{name}",
                f"volume_iou_{name}",
            )
        ],
    ]
    frame_fields.append(f"cldice_{needle_name}")
    for name, _ in foreground_labels:
        video_fields.extend([f"std_dice_{name}", f"std_iou_{name}"])
    video_fields.extend([f"cldice_{needle_name}", f"std_cldice_{needle_name}",
                         f"num_evaluable_cldice_frames_{needle_name}"])
    write_csv(
        output_folder / "frame_segmentation_metrics.csv",
        frame_rows,
        frame_fields,
    )
    write_csv(
        output_folder / "video_segmentation_metrics.csv",
        video_rows,
        video_fields,
    )

    summary_path = output_folder / "video_segmentation_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    write_paper_table(output_folder, summary, args, lesion_name, needle_name)

    print(f"\nComplete-video {args.split} segmentation evaluation finished")
    print(
        "  Mean full-volume foreground Dice: "
        + format_optional_metric(summary["foreground_mean"]["Dice"])
    )
    for label_name, _ in foreground_labels:
        metrics = summary["per_class"][label_name]
        print(
            f"  {label_name} volume-macro Dice: "
            f"{format_optional_metric(metrics['dice']['volume_macro']['mean'])}"
        )
        print(
            f"  {label_name} volume-macro IoU : "
            f"{format_optional_metric(metrics['iou']['volume_macro']['mean'])}"
        )
        print(
            f"  {label_name} video-macro Dice: "
            f"{format_optional_metric(metrics['dice']['video_macro']['mean'])}"
        )
        print(
            f"  {label_name} video-macro IoU : "
            f"{format_optional_metric(metrics['iou']['video_macro']['mean'])}"
        )
        print(
            f"  {label_name} frame-macro Dice: "
            f"{format_optional_metric(metrics['dice']['frame_macro']['mean'])}"
        )
        print(
            f"  {label_name} frame-macro IoU : "
            f"{format_optional_metric(metrics['iou']['frame_macro']['mean'])}"
        )
    print(f"  output: {output_folder}")
    print(f"  summary: {summary_path}")


def initialize_predictor(args, model_folder):
    """Training runtime imports stay outside saved-mask evaluation."""
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.set_num_threads(1)
    predictor = nnUNetPredictor(
        tile_step_size=args.step_size, use_gaussian=True,
        use_mirroring=not args.disable_tta, perform_everything_on_device=False,
        device=device, verbose=False, allow_tqdm=True)
    predictor.initialize_from_trained_model_folder(
        str(model_folder), use_folds=(args.fold,), checkpoint_name=args.checkpoint)
    predictor.network.eval()
    return predictor, device


def infer_case(predictor, preprocessor, reader_writer, image_files, label_path, case_id):
    import torch
    from nnunetv2.inference.export_prediction import (
        convert_predicted_logits_to_segmentation_with_correct_shape,
    )
    data, _, properties = preprocessor.run_case(
        image_files, None, predictor.plans_manager,
        predictor.configuration_manager, predictor.dataset_json)
    reference, _ = reader_writer.read_seg(str(label_path))
    reference = normalize_reference(reference, case_id)
    tensor = torch.from_numpy(np.asarray(data, dtype=np.float32))
    logits = predictor.predict_logits_from_preprocessed_data(tensor)
    prediction = convert_predicted_logits_to_segmentation_with_correct_shape(
        logits, predictor.plans_manager, predictor.configuration_manager,
        predictor.label_manager, properties, return_probabilities=False)
    return np.asarray(prediction), reference, properties


if __name__ == "__main__":
    main()
