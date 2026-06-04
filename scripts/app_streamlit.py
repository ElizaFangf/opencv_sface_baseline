import json
import pickle
import re
import sys
from datetime import datetime
from pathlib import Path

import cv2 as cv
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parent))
from sface_core import OpenCVSFaceSystem


PROJECT_ROOT = Path(__file__).resolve().parents[1]
YUNET_MODEL = PROJECT_ROOT / "models/face_detection_yunet_2023mar.onnx"
SFACE_MODEL = PROJECT_ROOT / "models/face_recognition_sface_2021dec.onnx"
GALLERY_PATH = PROJECT_ROOT / "outputs/gallery_sface.pkl"
RESULTS_DIR = PROJECT_ROOT / "outputs/results"


@st.cache_resource
def load_system():
    return OpenCVSFaceSystem(
        yunet_model=str(YUNET_MODEL),
        sface_model=str(SFACE_MODEL),
        recog_threshold=0.45,
    )


@st.cache_resource
def load_gallery():
    with GALLERY_PATH.open("rb") as f:
        return pickle.load(f)


def pil_to_bgr(pil_img: Image.Image):
    rgb = np.array(pil_img.convert("RGB"))
    return cv.cvtColor(rgb, cv.COLOR_RGB2BGR)


def bgr_to_rgb(bgr):
    return cv.cvtColor(bgr, cv.COLOR_BGR2RGB)


def sanitize_stem(filename: str) -> str:
    stem = Path(filename).stem
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("._")
    return stem or "uploaded"


def format_results(results):
    rows = []
    json_faces = []

    for idx, result in enumerate(results, start=1):
        bbox = [int(v) for v in result["bbox"]]
        similarity = float(result["similarity"])
        det_score = float(result["det_score"])

        rows.append(
            {
                "序号": idx,
                "身份编号": result["identity_id"],
                "姓名": result["name"],
                "相似度": round(similarity, 4),
                "检测置信度": round(det_score, 4),
                "bbox": bbox,
            }
        )
        json_faces.append(
            {
                "identity_id": result["identity_id"],
                "name": result["name"],
                "bbox": bbox,
                "similarity": round(similarity, 6),
                "det_score": round(det_score, 6),
            }
        )

    return pd.DataFrame(rows), json_faces


def encode_jpg(image_bgr):
    ok, buffer = cv.imencode(".jpg", image_bgr)
    if not ok:
        raise RuntimeError("Failed to encode result image.")
    return buffer.tobytes()


def build_record(image_name, threshold, faces):
    return {
        "image": image_name,
        "threshold": threshold,
        "face_count": len(faces),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "faces": faces,
    }


def save_outputs(stem, image_bytes, record, table_df):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    image_path = RESULTS_DIR / f"{stem}_result.jpg"
    json_path = RESULTS_DIR / f"{stem}_result.json"
    csv_path = RESULTS_DIR / f"{stem}_result.csv"

    image_path.write_bytes(image_bytes)
    json_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    table_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    return image_path, json_path, csv_path


def inject_page_style():
    st.markdown(
        """
        <style>
        .block-container {
            max-width: 1400px;
            padding-left: 2rem;
            padding-right: 2rem;
        }
        div.stButton > button,
        div.stDownloadButton > button {
            width: 100%;
            min-height: 2.8rem;
            white-space: nowrap;
            padding-left: 0.5rem;
            padding-right: 0.5rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_one_image(uploaded_file, system, threshold, key_prefix):
    pil_img = Image.open(uploaded_file)
    image = pil_to_bgr(pil_img)
    results = system.recognize(image, load_gallery())
    vis = system.draw_results(image, results)
    image_bytes = encode_jpg(vis)
    table_df, json_faces = format_results(results)
    record = build_record(uploaded_file.name, threshold, json_faces)
    record_json = json.dumps(record, ensure_ascii=False, indent=2)

    col1, col2 = st.columns([1, 1], gap="medium")
    with col1:
        st.subheader("原图")
        st.image(pil_img, use_container_width=True)
    with col2:
        st.subheader("识别结果")
        st.image(bgr_to_rgb(vis), use_container_width=True)

    st.subheader("识别结果表格")
    if table_df.empty:
        st.warning("未检测到人脸")
    else:
        st.dataframe(table_df, use_container_width=True, hide_index=True)

    dl_col1, dl_col2, dl_col3, save_col = st.columns([1, 1, 1, 1], gap="small")
    with dl_col1:
        st.download_button(
            "下载识别结果图片",
            data=image_bytes,
            file_name=f"{sanitize_stem(uploaded_file.name)}_result.jpg",
            mime="image/jpeg",
            key=f"{key_prefix}_download_image",
        )
    with dl_col2:
        st.download_button(
            "下载 JSON 结果",
            data=record_json.encode("utf-8"),
            file_name=f"{sanitize_stem(uploaded_file.name)}_result.json",
            mime="application/json",
            key=f"{key_prefix}_download_json",
        )
    with dl_col3:
        st.download_button(
            "下载 CSV 表格",
            data=table_df.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"{sanitize_stem(uploaded_file.name)}_result.csv",
            mime="text/csv",
            key=f"{key_prefix}_download_csv",
        )

    with save_col:
        save_clicked = st.button("保存本次识别记录", key=f"{key_prefix}_save")

    if save_clicked:
        image_path, json_path, csv_path = save_outputs(
            sanitize_stem(uploaded_file.name),
            image_bytes,
            record,
            table_df,
        )
        st.success(f"已保存：{image_path.name}, {json_path.name}, {csv_path.name}")

    with st.expander("查看 JSON 结构化结果"):
        st.json(record)


def main():
    st.set_page_config(page_title="YuNet + SFace Demo", layout="wide")
    inject_page_style()
    st.title("OpenCV YuNet + SFace Face Recognition")

    if not YUNET_MODEL.exists() or not SFACE_MODEL.exists():
        st.error("Model files are missing. Put YuNet and SFace ONNX files under models/.")
        st.stop()

    if not GALLERY_PATH.exists():
        st.error("Gallery file is missing. Run: python scripts/build_gallery.py")
        st.stop()

    system = load_system()
    gallery = load_gallery()

    with st.sidebar:
        threshold = st.slider(
            "Recognition threshold",
            min_value=0.10,
            max_value=0.80,
            value=0.45,
            step=0.01,
        )
        system.recog_threshold = threshold
        st.caption(f"Registered identities: {len(gallery)}")

    uploaded_files = st.file_uploader(
        "上传测试图片",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
    )

    if not uploaded_files:
        st.info("上传一张或多张图片后，系统会显示检测框、身份预测和结构化结果。")
        return

    st.caption(f"本次上传 {len(uploaded_files)} 张图片。")
    for idx, uploaded_file in enumerate(uploaded_files, start=1):
        with st.container(border=True):
            st.markdown(f"### {idx}. {uploaded_file.name}")
            render_one_image(uploaded_file, system, threshold, f"image_{idx}_{sanitize_stem(uploaded_file.name)}")


if __name__ == "__main__":
    main()
