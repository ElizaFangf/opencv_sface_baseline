# OpenCV YuNet + SFace 人脸识别系统

本项目实现了一个基于 OpenCV Zoo 的轻量级本地人脸识别系统，支持注册建库、单图识别、CelebA 100 类评估、自收集 20 类评估和 Streamlit 前端 demo。

系统使用：

- 人脸检测模型：YuNet
- 人脸特征提取模型：SFace
- 身份匹配方法：余弦相似度
- 前端展示：Streamlit

所有推理均在本地完成，不调用云端 API。

## 项目结构

```text
opencv_sface_baseline/
├── models/
│   ├── face_detection_yunet_2023mar.onnx
│   └── face_recognition_sface_2021dec.onnx
│
├── dataset/
│   ├── identities.csv
│   ├── registered/
│   │   ├── p01/
│   │   ├── p02/
│   │   ├── ...
│   │   └── p20/
│   └── test/
│       ├── images/
│       └── annotations.jsonl
│
├── celeba_100_identities_3reg_3test/
│   ├── register/
│   └── test/
│
├── outputs/
│   ├── gallery_sface.pkl
│   ├── results/
│   └── metrics/
│
├── scripts/
│   ├── sface_core.py
│   ├── build_gallery.py
│   ├── recognize_image.py
│   ├── eval_20ids.py
│   ├── eval_celeba100.py
│   └── app_streamlit.py
│
├── requirements.txt
└── README.md
```

## 环境配置

推荐使用 Python 3.10 或 3.11。

```powershell
cd C:\codes\opencv_sface_baseline
conda create -n sface python=3.10 -y
conda activate sface
python -m pip install -r requirements.txt
```

检查依赖：

```powershell
python -c "import cv2, numpy, pandas, streamlit, PIL, tqdm; print(cv2.__version__)"
```

## 模型文件

模型文件不上传到 GitHub，需要自行下载并放到 `models/` 目录。

```text
models/
├── face_detection_yunet_2023mar.onnx
└── face_recognition_sface_2021dec.onnx
```

模型来源：

- YuNet：OpenCV Zoo `face_detection_yunet_2023mar.onnx`
- SFace：OpenCV Zoo `face_recognition_sface_2021dec.onnx`

## CelebA 100 类评估

数据集不上传到 GitHub，需要自行放到项目目录。

```text
celeba_100_identities_3reg_3test/
├── register/
│   ├── identity_00070/
│   ├── identity_00212/
│   ├── ...
│   └── identity_xxxxx/
└── test/
    ├── identity_00070/
    ├── identity_00212/
    ├── ...
    └── identity_xxxxx/
```

运行：

```powershell
cd C:\codes\opencv_sface_baseline
conda activate sface
python scripts\eval_celeba100.py
```

当前实验结果：

```text
Total: 300
Correct: 296
Detection failures: 0
Top-1 Accuracy: 0.9867
```

## 自收集 20 类数据集

自收集数据集不上传到 GitHub，需要自行放到 `dataset/` 目录。

```text
dataset/
├── identities.csv
├── registered/
│   ├── p01/
│   │   ├── p01_r01.jpg
│   │   └── ...
│   ├── p02/
│   │   ├── p02_r01.jpg
│   │   └── ...
│   ├── ...
│   └── p20/
│       ├── p20_r01.jpg
│       └── ...
└── test/
    ├── images/
    │   ├── p01_t01.jpg
    │   ├── p01_t02.jpg
    │   └── ...
    └── annotations.jsonl
```

`identities.csv` 示例：

```csv
identity_id,name
p01,成龙
p02,章子怡
```

`annotations.jsonl` 采用 JSON Lines 格式，每一行表示一张测试图片：

```json
{"image":"dataset/test/images/p01_t01.jpg","image_type":"multi","faces":[{"identity_id":"p01","bbox":[189,98,41,57]},{"identity_id":"unknown","bbox":[82,43,44,63]}]}
```

其中 bbox 格式为：

```text
[x, y, width, height]
```

构建身份库：

```powershell
python scripts\build_gallery.py
```

评估自收集 20 类数据集：

```powershell
python scripts\eval_20ids.py --threshold 0.45
```

当前阈值 `0.45` 下的实验结果：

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

指标说明：

- `Known-ID Top-1 Accuracy`：只统计 `p01` 到 `p20` 的已知身份人脸。
- `Unknown rejection accuracy`：统计标注为 `unknown` 的人脸是否被正确拒识。
- `Overall annotated-face accuracy`：统计所有标注人脸，包括已知身份和 unknown。

## 单图识别

```powershell
python scripts\recognize_image.py --image dataset\test\images\p01_t01.jpg --threshold 0.45 --output outputs\results\p01_t01_result.jpg
```

输出图像会保存到：

```text
outputs/results/
```

## 前端 Demo

运行：

```powershell
cd C:\codes\opencv_sface_baseline
conda activate sface
streamlit run scripts\app_streamlit.py
```

浏览器打开：

```text
http://localhost:8501
```

前端功能：

- 上传一张或多张测试图片。
- 并排显示原图和识别结果图。
- 展示身份编号、姓名、相似度、检测置信度和 bbox。
- 下载识别结果图片、JSON 结果和 CSV 表格。
- 保存本次识别记录到 `outputs/results/`。
- 在侧边栏调整识别阈值。

## 阈值说明

系统使用余弦相似度进行身份匹配：

```text
相似度 >= 阈值：识别为最相似的注册身份
相似度 < 阈值：识别为 unknown
```

本项目默认阈值为 `0.45`。该阈值是在当前模型和当前数据集上的经验值，不是所有人脸识别模型通用的固定阈值。

可使用以下命令比较不同阈值：

```powershell
python scripts\eval_20ids.py --threshold 0.35
python scripts\eval_20ids.py --threshold 0.40
python scripts\eval_20ids.py --threshold 0.45
python scripts\eval_20ids.py --threshold 0.50
python scripts\eval_20ids.py --threshold 0.55
```

## 注意事项

- `models/*.onnx` 已在 `.gitignore` 中忽略，模型文件不会上传到 GitHub。
- `dataset/` 和 `celeba_100_identities_3reg_3test/` 已在 `.gitignore` 中忽略，数据集不会上传到 GitHub。
- `outputs/gallery_sface.pkl` 和运行生成的结果文件也会被忽略。
- 克隆项目后，需要重新下载模型并准备数据集。
