import argparse
import json
import pickle
import sys
from pathlib import Path

import cv2 as cv
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parent))
from sface_core import OpenCVSFaceSystem


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def iou_xywh(box_a, box_b) -> float:
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b

    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh

    inter_x1 = max(ax, bx)
    inter_y1 = max(ay, by)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    union = aw * ah + bw * bh - inter_area
    return inter_area / union if union > 0 else 0.0


def load_annotations(path: Path):
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def find_best_prediction(gt_bbox, predictions, used, iou_threshold=0.3):
    best_idx = -1
    best_iou = 0.0

    for idx, pred in enumerate(predictions):
        if idx in used:
            continue

        cur_iou = iou_xywh(gt_bbox, pred["bbox"])
        if cur_iou > best_iou:
            best_iou = cur_iou
            best_idx = idx

    if best_iou >= iou_threshold:
        return best_idx, best_iou
    return -1, best_iou


def evaluate(args):
    with args.gallery.open("rb") as f:
        gallery = pickle.load(f)

    system = OpenCVSFaceSystem(
        yunet_model=str(args.yunet_model),
        sface_model=str(args.sface_model),
        recog_threshold=args.threshold,
    )

    records = load_annotations(args.annotations)
    total_known = 0
    correct_known = 0
    missed_known = 0
    total_unknown = 0
    correct_unknown = 0
    missed_unknown = 0
    details = []

    for rec in tqdm(records, desc="Evaluate 20 identities"):
        image_path = Path(rec["image"])
        if not image_path.is_absolute():
            image_path = PROJECT_ROOT / image_path

        image = cv.imread(str(image_path))
        if image is None:
            print(f"[WARN] cannot read image: {image_path}")
            continue

        predictions = system.recognize(image, gallery)
        used_pred = set()

        for face in rec["faces"]:
            gt_id = face["identity_id"]
            gt_bbox = face["bbox"]

            if gt_id == "unknown":
                total_unknown += 1
            else:
                total_known += 1

            pred_idx, matched_iou = find_best_prediction(
                gt_bbox,
                predictions,
                used_pred,
                iou_threshold=args.iou_threshold,
            )

            if pred_idx == -1:
                if gt_id == "unknown":
                    missed_unknown += 1
                else:
                    missed_known += 1
                details.append(
                    {
                        "image": str(image_path),
                        "gt": gt_id,
                        "pred": "detect_missed",
                        "iou": matched_iou,
                    }
                )
                continue

            used_pred.add(pred_idx)
            pred_id = predictions[pred_idx]["identity_id"]
            if gt_id == "unknown" and pred_id == "unknown":
                correct_unknown += 1
            elif pred_id == gt_id:
                correct_known += 1

            details.append(
                {
                    "image": str(image_path),
                    "gt": gt_id,
                    "pred": pred_id,
                    "iou": matched_iou,
                    "similarity": predictions[pred_idx]["similarity"],
                }
            )

    known_acc = correct_known / total_known if total_known > 0 else 0
    unknown_reject_acc = correct_unknown / total_unknown if total_unknown > 0 else 0
    total_faces = total_known + total_unknown
    overall_correct = correct_known + correct_unknown
    overall_acc = overall_correct / total_faces if total_faces > 0 else 0

    print("=" * 60)
    print("Self-collected 20 identities evaluation")
    print(f"Known face count: {total_known}")
    print(f"Correct recognitions: {correct_known}")
    print(f"Missed detections: {missed_known}")
    print(f"Known-ID Top-1 Accuracy: {known_acc:.4f}")
    print("-" * 60)
    print(f"Unknown face count: {total_unknown}")
    print(f"Correct unknown rejections: {correct_unknown}")
    print(f"Missed unknown detections: {missed_unknown}")
    print(f"Unknown rejection accuracy: {unknown_reject_acc:.4f}")
    print("-" * 60)
    print(f"All annotated faces: {total_faces}")
    print(f"Overall correct: {overall_correct}")
    print(f"Overall annotated-face accuracy: {overall_acc:.4f}")
    print("=" * 60)

    print("\nFailure samples:")
    fail_count = 0
    for detail in details:
        if detail["gt"] != detail["pred"]:
            print(detail)
            fail_count += 1
            if fail_count >= 20:
                break


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate SFace on the 20-id collected dataset.")
    parser.add_argument("--yunet-model", type=Path, default=PROJECT_ROOT / "models/face_detection_yunet_2023mar.onnx")
    parser.add_argument("--sface-model", type=Path, default=PROJECT_ROOT / "models/face_recognition_sface_2021dec.onnx")
    parser.add_argument("--gallery", type=Path, default=PROJECT_ROOT / "outputs/gallery_sface.pkl")
    parser.add_argument("--annotations", type=Path, default=PROJECT_ROOT / "dataset/test/annotations.jsonl")
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--iou-threshold", type=float, default=0.3)
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
