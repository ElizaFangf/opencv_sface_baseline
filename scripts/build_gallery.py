import argparse
import os
import pickle
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parent))
from sface_core import OpenCVSFaceSystem, l2_normalize


PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp")


def read_identities(csv_path: Path) -> dict:
    if not csv_path.exists():
        return {}

    df = pd.read_csv(csv_path)
    mapping = {}
    for _, row in df.iterrows():
        identity_id = str(row["identity_id"])
        name = str(row["name"]) if "name" in df.columns else identity_id
        mapping[identity_id] = name
    return mapping


def build_gallery(args) -> dict:
    args.output.parent.mkdir(parents=True, exist_ok=True)

    system = OpenCVSFaceSystem(
        yunet_model=str(args.yunet_model),
        sface_model=str(args.sface_model),
        recog_threshold=args.threshold,
    )

    id_to_name = read_identities(args.identities_csv)
    gallery = {}

    if not args.register_dir.exists():
        raise FileNotFoundError(f"Register directory not found: {args.register_dir}")

    for person_dir in tqdm(sorted(args.register_dir.iterdir()), desc="Build gallery"):
        if not person_dir.is_dir():
            continue

        identity_id = person_dir.name
        features = []

        for img_path in sorted(person_dir.iterdir()):
            if img_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue

            image = cv.imread(str(img_path))
            if image is None:
                print(f"[WARN] failed to read image: {img_path}")
                continue

            face_items = system.extract_features(image)
            if not face_items:
                print(f"[WARN] no face detected: {img_path}")
                continue

            face_items = sorted(face_items, key=lambda x: x["score"], reverse=True)
            features.append(face_items[0]["feature"])

        if not features:
            print(f"[WARN] no valid registration features for {identity_id}")
            continue

        gallery[identity_id] = {
            "name": id_to_name.get(identity_id, identity_id),
            "feature": l2_normalize(np.mean(features, axis=0)),
            "num_register_images": len(features),
        }

    with args.output.open("wb") as f:
        pickle.dump(gallery, f)

    print(f"[OK] gallery saved: {args.output}")
    print(f"[OK] valid identities: {len(gallery)}")
    return gallery


def parse_args():
    parser = argparse.ArgumentParser(description="Build SFace identity gallery.")
    parser.add_argument("--yunet-model", type=Path, default=PROJECT_ROOT / "models/face_detection_yunet_2023mar.onnx")
    parser.add_argument("--sface-model", type=Path, default=PROJECT_ROOT / "models/face_recognition_sface_2021dec.onnx")
    parser.add_argument("--identities-csv", type=Path, default=PROJECT_ROOT / "dataset/identities.csv")
    parser.add_argument("--register-dir", type=Path, default=PROJECT_ROOT / "dataset/registered")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs/gallery_sface.pkl")
    parser.add_argument("--threshold", type=float, default=0.35)
    return parser.parse_args()


if __name__ == "__main__":
    build_gallery(parse_args())
