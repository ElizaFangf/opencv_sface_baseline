import cv2 as cv
import numpy as np


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = x.astype(np.float32).reshape(-1)
    return x / (np.linalg.norm(x) + eps)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(l2_normalize(a), l2_normalize(b)))


class OpenCVSFaceSystem:
    def __init__(
        self,
        yunet_model: str,
        sface_model: str,
        input_size=(640, 640),
        score_threshold=0.6,
        nms_threshold=0.3,
        top_k=5000,
        recog_threshold=0.35,
    ):
        self.input_size = input_size
        self.recog_threshold = recog_threshold

        self.detector = cv.FaceDetectorYN.create(
            yunet_model,
            "",
            input_size,
            score_threshold,
            nms_threshold,
            top_k,
        )
        self.recognizer = cv.FaceRecognizerSF.create(sface_model, "")

    def _set_input_size(self, image: np.ndarray) -> None:
        h, w = image.shape[:2]
        self.detector.setInputSize((w, h))

    def detect_faces(self, image: np.ndarray):
        self._set_input_size(image)
        _, faces = self.detector.detect(image)
        if faces is None:
            return []
        return faces

    def extract_feature_from_face(self, image: np.ndarray, face: np.ndarray) -> np.ndarray:
        aligned_face = self.recognizer.alignCrop(image, face)
        feature = self.recognizer.feature(aligned_face)
        return l2_normalize(feature)

    def extract_features(self, image: np.ndarray):
        faces = self.detect_faces(image)
        results = []

        for face in faces:
            feature = self.extract_feature_from_face(image, face)
            x, y, w, h = face[:4].astype(int)
            score = float(face[-1])
            results.append(
                {
                    "bbox": [int(x), int(y), int(w), int(h)],
                    "score": score,
                    "feature": feature,
                    "raw_face": face,
                }
            )

        return results

    def match_identity(self, feature: np.ndarray, gallery: dict) -> dict:
        best_id = "unknown"
        best_name = "unknown"
        best_score = -1.0

        for identity_id, item in gallery.items():
            score = cosine_similarity(feature, item["feature"])
            if score > best_score:
                best_score = score
                best_id = identity_id
                best_name = item.get("name", identity_id)

        if best_score < self.recog_threshold:
            return {
                "identity_id": "unknown",
                "name": "unknown",
                "similarity": best_score,
            }

        return {
            "identity_id": best_id,
            "name": best_name,
            "similarity": best_score,
        }

    def recognize(self, image: np.ndarray, gallery: dict):
        face_features = self.extract_features(image)
        outputs = []

        for item in face_features:
            pred = self.match_identity(item["feature"], gallery)
            outputs.append(
                {
                    "bbox": item["bbox"],
                    "det_score": item["score"],
                    "identity_id": pred["identity_id"],
                    "name": pred["name"],
                    "similarity": pred["similarity"],
                }
            )

        return outputs

    @staticmethod
    def draw_results(image: np.ndarray, results):
        vis = image.copy()

        for r in results:
            x, y, w, h = r["bbox"]
            color = (0, 160, 0) if r["identity_id"] != "unknown" else (0, 0, 255)
            label = f'{r["identity_id"]} {r["name"]} {r["similarity"]:.2f}'

            cv.rectangle(vis, (x, y), (x + w, y + h), color, 2)
            cv.putText(
                vis,
                label,
                (x, max(20, y - 8)),
                cv.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
            )

        return vis
