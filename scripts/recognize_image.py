import argparse
import pickle
import sys
from pathlib import Path

import cv2 as cv

sys.path.append(str(Path(__file__).resolve().parent))
from sface_core import OpenCVSFaceSystem


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(description="Recognize faces in one image.")
    parser.add_argument("--image", type=Path, required=True, help="Input image path.")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs/results/result.jpg")
    parser.add_argument("--gallery", type=Path, default=PROJECT_ROOT / "outputs/gallery_sface.pkl")
    parser.add_argument("--yunet-model", type=Path, default=PROJECT_ROOT / "models/face_detection_yunet_2023mar.onnx")
    parser.add_argument("--sface-model", type=Path, default=PROJECT_ROOT / "models/face_recognition_sface_2021dec.onnx")
    parser.add_argument("--threshold", type=float, default=0.35)
    return parser.parse_args()


def main():
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.gallery.open("rb") as f:
        gallery = pickle.load(f)

    system = OpenCVSFaceSystem(
        yunet_model=str(args.yunet_model),
        sface_model=str(args.sface_model),
        recog_threshold=args.threshold,
    )

    image = cv.imread(str(args.image))
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {args.image}")

    results = system.recognize(image, gallery)
    vis = system.draw_results(image, results)
    cv.imwrite(str(args.output), vis)

    print("Recognition results:")
    for result in results:
        print(result)
    print(f"Visualization saved: {args.output}")


if __name__ == "__main__":
    main()
