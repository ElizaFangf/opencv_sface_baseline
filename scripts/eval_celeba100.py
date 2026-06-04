import argparse
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parent))
from sface_core import OpenCVSFaceSystem, cosine_similarity, l2_normalize


PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp")


def extract_one_face_feature(system: OpenCVSFaceSystem, img_path: Path):
    image = cv.imread(str(img_path))
    if image is None:
        return None

    face_items = system.extract_features(image)
    if not face_items:
        return None

    face_items = sorted(face_items, key=lambda x: x["score"], reverse=True)
    return face_items[0]["feature"]


def build_celeba_gallery(system: OpenCVSFaceSystem, register_dir: Path) -> dict:
    gallery = {}

    for person_dir in tqdm(sorted(register_dir.iterdir()), desc="Build CelebA gallery"):
        if not person_dir.is_dir():
            continue

        features = []
        for img_path in sorted(person_dir.iterdir()):
            if img_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue

            feature = extract_one_face_feature(system, img_path)
            if feature is not None:
                features.append(feature)

        if features:
            gallery[person_dir.name] = l2_normalize(np.mean(features, axis=0))

    return gallery


def predict(feature, gallery: dict):
    best_id = None
    best_score = -1.0

    for identity_id, ref_feature in gallery.items():
        score = cosine_similarity(feature, ref_feature)
        if score > best_score:
            best_score = score
            best_id = identity_id

    return best_id, best_score


def evaluate(args):
    system = OpenCVSFaceSystem(
        yunet_model=str(args.yunet_model),
        sface_model=str(args.sface_model),
        recog_threshold=0.0,
    )

    gallery = build_celeba_gallery(system, args.register_dir)
    total = 0
    correct = 0
    failed_detection = 0
    samples = []

    for person_dir in tqdm(sorted(args.test_dir.iterdir()), desc="Evaluate CelebA"):
        if not person_dir.is_dir():
            continue

        gt_id = person_dir.name
        for img_path in sorted(person_dir.iterdir()):
            if img_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue

            feature = extract_one_face_feature(system, img_path)
            total += 1

            if feature is None:
                failed_detection += 1
                samples.append((str(img_path), gt_id, "detect_failed", -1))
                continue

            pred_id, score = predict(feature, gallery)
            if pred_id == gt_id:
                correct += 1
            samples.append((str(img_path), gt_id, pred_id, score))

    acc = correct / total if total > 0 else 0

    print("=" * 60)
    print("CelebA 100 identities evaluation")
    print(f"Total: {total}")
    print(f"Correct: {correct}")
    print(f"Detection failures: {failed_detection}")
    print(f"Top-1 Accuracy: {acc:.4f}")
    print("=" * 60)

    print("\nSample results:")
    for sample in samples[:20]:
        print(sample)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate SFace on CelebA 100 identities.")
    parser.add_argument("--yunet-model", type=Path, default=PROJECT_ROOT / "models/face_detection_yunet_2023mar.onnx")
    parser.add_argument("--sface-model", type=Path, default=PROJECT_ROOT / "models/face_recognition_sface_2021dec.onnx")
    parser.add_argument("--register-dir", type=Path, default=PROJECT_ROOT / "celeba_100_identities_3reg_3test/register")
    parser.add_argument("--test-dir", type=Path, default=PROJECT_ROOT / "celeba_100_identities_3reg_3test/test")
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
