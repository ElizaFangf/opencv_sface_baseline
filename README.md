# OpenCV YuNet + SFace Face Recognition Baseline

This project implements a lightweight local face recognition system based on OpenCV Zoo:

- Face detection: YuNet
- Face feature extraction: SFace
- Matching: cosine similarity
- Frontend demo: Streamlit

It is designed for an AI course team project and can be used as a lightweight baseline for comparison with InsightFace.

## Project Structure

```text
opencv_sface_baseline/
  models/
    face_detection_yunet_2023mar.onnx
    face_recognition_sface_2021dec.onnx

  dataset/
    identities.csv
    registered/
      p01/
      p02/
      ...
      p20/
    test/
      images/
      annotations.jsonl

  celeba_100_identities_3reg_3test/
    register/
    test/

  outputs/
    gallery_sface.pkl
    results/
    metrics/

  scripts/
    sface_core.py
    build_gallery.py
    recognize_image.py
    eval_20ids.py
    eval_celeba100.py
    app_streamlit.py

  requirements.txt
  README.md
```

## Environment

Recommended Python version: 3.10 or 3.11.

```powershell
cd C:\codes\opencv_sface_baseline
conda create -n sface python=3.10 -y
conda activate sface
python -m pip install -r requirements.txt
```

Check the environment:

```powershell
python -c "import cv2, numpy, pandas, streamlit, PIL, tqdm; print(cv2.__version__)"
```

## Model Files

Put the two ONNX model files under `models/`:

```text
models/face_detection_yunet_2023mar.onnx
models/face_recognition_sface_2021dec.onnx
```

Model sources:

- YuNet: OpenCV Zoo `face_detection_yunet_2023mar.onnx`
- SFace: OpenCV Zoo `face_recognition_sface_2021dec.onnx`

All inference is performed locally through OpenCV DNN APIs. No cloud API is used.

## CelebA 100-Identity Evaluation

Dataset structure:

```text
celeba_100_identities_3reg_3test/
  register/
    identity_00070/
    ...
  test/
    identity_00070/
    ...
```

Run:

```powershell
cd C:\codes\opencv_sface_baseline
conda activate sface
python scripts\eval_celeba100.py
```

Current result:

```text
Total: 300
Correct: 296
Detection failures: 0
Top-1 Accuracy: 0.9867
```

## Self-Collected 20-Identity Dataset

Registration images:

```text
dataset/registered/
  p01/
    reg_01.jpg
    reg_02.jpg
  p02/
    reg_01.jpg
  ...
  p20/
```

Test images and annotations:

```text
dataset/test/
  images/
    p01_t01.jpg
    ...
  annotations.jsonl
```

Annotation format:

```json
{"image":"dataset/test/images/p01_t01.jpg","image_type":"multi","faces":[{"identity_id":"p01","bbox":[189,98,41,57]},{"identity_id":"unknown","bbox":[82,43,44,63]}]}
```

The bbox format is:

```text
[x, y, width, height]
```

Build the identity gallery:

```powershell
python scripts\build_gallery.py
```

Evaluate:

```powershell
python scripts\eval_20ids.py --threshold 0.45
```

Current result at threshold `0.45`:

```text
Known face count: 62
Correct recognitions: 62
Missed detections: 0
Known-ID Top-1 Accuracy: 1.0000

Unknown face count: 142
Correct unknown rejections: 136
Missed unknown detections: 2
Unknown rejection accuracy: 0.9577

All annotated faces: 204
Overall correct: 198
Overall annotated-face accuracy: 0.9706
```

Note: `Known-ID Top-1 Accuracy` only evaluates faces labeled as `p01` to `p20`. `Unknown rejection accuracy` evaluates whether faces labeled as `unknown` are correctly rejected.

## Single-Image Recognition

```powershell
python scripts\recognize_image.py --image dataset\test\images\p01_t01.jpg --threshold 0.45 --output outputs\results\p01_t01_result.jpg
```

## Streamlit Frontend Demo

Run:

```powershell
cd C:\codes\opencv_sface_baseline
conda activate sface
streamlit run scripts\app_streamlit.py
```

Open:

```text
http://localhost:8501
```

Frontend features:

- Upload one or more test images.
- Display original image and recognition result side by side.
- Show a clean result table with identity id, name, similarity, detection confidence, and bbox.
- Download result image, JSON result, and CSV table.
- Save current recognition record under `outputs/results/`.
- Adjust recognition threshold from the sidebar.

## Threshold Choice

The recognition threshold is used to decide whether a face should be assigned to a registered identity or rejected as `unknown`.

For this project, threshold `0.45` gives a good balance between known-identity recognition and unknown rejection on the current self-collected dataset. This threshold is an empirical hyperparameter for the current model and dataset, not a universal face recognition threshold.

Example threshold sweep:

```powershell
python scripts\eval_20ids.py --threshold 0.35
python scripts\eval_20ids.py --threshold 0.40
python scripts\eval_20ids.py --threshold 0.45
python scripts\eval_20ids.py --threshold 0.50
python scripts\eval_20ids.py --threshold 0.55
```

## Report Comparison Table

| Method | Detector | Recognizer | CelebA100 Top-1 | Self-Collected Known-ID Top-1 | Unknown Rejection | Overall Annotated-Face Accuracy | Notes |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| InsightFace | RetinaFace/SCRFD | ArcFace | TBD | TBD | TBD | TBD | Higher accuracy and robustness, larger dependency stack |
| OpenCV YuNet + SFace | YuNet | SFace | 98.67% | 100.00% | 95.77% | 97.06% | Lightweight local inference and easy deployment |

## Notes

- Use high-quality, single-person registration images whenever possible.
- Each identity should have at least 3 to 5 registration images.
- More diverse registration images improve robustness under pose, lighting, and expression changes.
- If many unknown faces are misclassified as known identities, increase the threshold or add a top-2 margin rule.

## Upload to GitHub

Initialize git:

```powershell
cd C:\codes\opencv_sface_baseline
git init
git add .
git commit -m "Initial OpenCV YuNet SFace baseline"
```

Create a new empty repository on GitHub, for example:

```text
opencv_sface_baseline
```

Then connect and push:

```powershell
git branch -M main
git remote add origin https://github.com/YOUR_NAME/opencv_sface_baseline.git
git push -u origin main
```

If the repository already has a remote:

```powershell
git remote -v
git remote set-url origin https://github.com/YOUR_NAME/opencv_sface_baseline.git
git push -u origin main
```

If GitHub rejects large files, install Git LFS and track ONNX models:

```powershell
git lfs install
git lfs track "*.onnx"
git add .gitattributes models/*.onnx
git commit -m "Track ONNX models with Git LFS"
git push
```
