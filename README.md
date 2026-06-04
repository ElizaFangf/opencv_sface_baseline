# OpenCV YuNet + SFace 人脸识别系统

本项目实现了一个基于 OpenCV Zoo 的轻量级本地人脸识别系统，可用于人工智能课程团队大作业中的模型对比实验。

系统使用：

- 人脸检测模型：YuNet
- 人脸特征提取模型：SFace
- 身份匹配方法：余弦相似度
- 前端展示：Streamlit

系统支持注册建库、单图识别、CelebA 100 类评估、自收集 20 类评估，以及前端上传图片 demo。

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

检查依赖是否安装成功：

```powershell
python -c "import cv2, numpy, pandas, streamlit, PIL, tqdm; print(cv2.__version__)"
```

## 模型文件

模型文件不上传到 GitHub，需要自行下载并放到 `models/` 目录：

```text
models/face_detection_yunet_2023mar.onnx
models/face_recognition_sface_2021dec.onnx
```

模型来源：

- YuNet：OpenCV Zoo `face_detection_yunet_2023mar.onnx`
- SFace：OpenCV Zoo `face_recognition_sface_2021dec.onnx`

本项目所有推理均在本地完成，通过 OpenCV DNN 接口加载 ONNX 模型，不调用云端 API。

## CelebA 100 类评估

数据集结构：

```text
celeba_100_identities_3reg_3test/
  register/
    identity_00070/
    ...
  test/
    identity_00070/
    ...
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

即 CelebA 100 类身份识别 Top-1 准确率为 98.67%。

## 自收集 20 类数据集

注册图像目录：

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

测试图像和标注：

```text
dataset/test/
  images/
    p01_t01.jpg
    ...
  annotations.jsonl
```

标注文件采用 JSON Lines 格式，每一行表示一张图片：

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

- `Known-ID Top-1 Accuracy`：只统计 `p01` 到 `p20` 这 20 类已知身份。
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

前端功能包括：

- 上传一张或多张测试图片。
- 并排显示原图和识别结果图。
- 展示结构化识别结果表格，包括身份编号、姓名、相似度、检测置信度和 bbox。
- 下载带检测框的识别结果图片。
- 下载 JSON 识别结果。
- 下载 CSV 表格。
- 保存本次识别记录到 `outputs/results/`。
- 在侧边栏调整识别阈值。

## 阈值说明

系统使用余弦相似度进行身份匹配。识别阈值用于判断一张人脸是否属于注册身份库：

```text
相似度 >= 阈值：识别为最相似的注册身份
相似度 < 阈值：识别为 unknown
```

本项目在当前自收集数据集上比较了多个阈值，发现 `0.45` 在已知身份识别和 unknown 拒识之间取得较好平衡。因此前端和实验默认采用 `0.45`。

注意：`0.45` 是当前模型和当前数据集上的经验阈值，不是所有人脸识别模型通用的固定阈值。

可使用以下命令比较不同阈值：

```powershell
python scripts\eval_20ids.py --threshold 0.35
python scripts\eval_20ids.py --threshold 0.40
python scripts\eval_20ids.py --threshold 0.45
python scripts\eval_20ids.py --threshold 0.50
python scripts\eval_20ids.py --threshold 0.55
```

## 报告中的对比表

| 方法 | 检测模型 | 识别模型 | CelebA100 Top-1 | 自收集已知身份 Top-1 | Unknown 拒识率 | 整体标注人脸准确率 | 特点 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| InsightFace | RetinaFace/SCRFD | ArcFace | TBD | TBD | TBD | TBD | 精度和鲁棒性更高，依赖较多 |
| OpenCV YuNet + SFace | YuNet | SFace | 98.67% | 100.00% | 95.77% | 97.06% | 轻量、本地推理、部署简单 |

## 提高准确率的建议

- 每个身份建议准备 3 到 5 张高质量注册图。
- 注册图尽量选择单人、清晰、无遮挡、脸部较大的图片。
- 注册图最好覆盖不同光照、表情和轻微姿态变化。
- 如果 unknown 容易被误识别为已知身份，可以适当提高阈值。
- 也可以加入 Top-2 margin 判断，即第一相似度和第二相似度差距足够大时才接受识别结果。

## 上传到 GitHub

初始化 Git 仓库：

```powershell
cd C:\codes\opencv_sface_baseline
git init
git add .
git commit -m "Initial OpenCV YuNet SFace baseline"
```

然后在 GitHub 上新建一个空仓库，例如：

```text
opencv_sface_baseline
```

不要勾选：

```text
Add a README file
Add .gitignore
Choose a license
```

绑定远程仓库并推送：

```powershell
git branch -M main
git remote add origin https://github.com/YOUR_NAME/opencv_sface_baseline.git
git push -u origin main
```

其中 `YOUR_NAME` 替换为你的 GitHub 用户名。

如果已经添加过远程仓库，可以使用：

```powershell
git remote -v
git remote set-url origin https://github.com/YOUR_NAME/opencv_sface_baseline.git
git push -u origin main
```

## 注意事项

- `models/*.onnx` 已在 `.gitignore` 中忽略，模型文件不会上传到 GitHub。
- `outputs/gallery_sface.pkl` 和运行产生的结果图片、JSON、CSV 也会被忽略。
- 如果克隆本项目，需要重新下载模型文件并放入 `models/` 目录。
