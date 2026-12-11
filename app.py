from pathlib import Path
from typing import Any

import cv2
import gradio as gr
import numpy as np
from ultralytics import YOLO

from src.tactical_recognition import recognize_formation_from_boxes

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "best.pt"

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Không tìm thấy trọng số model tại: {MODEL_PATH}")

model = YOLO(str(MODEL_PATH))

LINE_COLORS_RGB = {
    "GK": (255, 215, 0),     # Vàng
    "DEF": (30, 144, 255),   # Xanh dương
    "MID": (50, 205, 50),    # Xanh lá
    "FWD": (231, 76, 60),    # Đỏ
    "UNKNOWN": (200, 200, 200),
}


def analyze_tactical_diagram(
    image_rgb: np.ndarray | None,
    conf: float,
    y_gap_threshold: float,
    gk_at_bottom: bool,
) -> tuple[np.ndarray | None, str, dict[str, Any]]:
    if image_rgb is None:
        return None, "Chưa có ảnh đầu vào", {}

    height, width = image_rgb.shape[:2]
    # Ultralytics nhận mảng numpy chuẩn BGR giống cv2.imread
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    results = model.predict(source=image_bgr, conf=conf, imgsz=640, verbose=False)
    res = results[0]

    if res.boxes is not None and len(res.boxes) > 0:
        boxes_np = res.boxes.xyxy.cpu().numpy()
        confs_np = res.boxes.conf.cpu().numpy()
    else:
        boxes_np = np.empty((0, 4), dtype=np.float32)
        confs_np = np.empty((0,), dtype=np.float32)

    recognition = recognize_formation_from_boxes(
        boxes_xyxy=boxes_np,
        confidences=confs_np,
        img_width=width,
        img_height=height,
        gk_at_bottom=gk_at_bottom,
        y_gap_threshold=y_gap_threshold,
    )

    canvas = image_rgb.copy()
    for node in recognition["nodes"]:
        x1, y1, x2, y2 = int(node["x1"]), int(node["y1"]), int(node["x2"]), int(node["y2"])
        color = LINE_COLORS_RGB.get(node["line"], (200, 200, 200))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        label = f"{node['role']} ({node['conf']:.2f})"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        label_y = max(y1 - 6, th + 6)
        cv2.rectangle(canvas, (x1, label_y - th - 4), (x1 + tw + 6, label_y + 2), color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 3, label_y - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    summary = (
        f"Sơ đồ: {recognition['formation']} | "
        f"Số cầu thủ phát hiện: {recognition['total_detected']}/11"
    )
    return canvas, summary, recognition


demo = gr.Interface(
    fn=analyze_tactical_diagram,
    inputs=[
        gr.Image(type="numpy", label="Tải lên ảnh sơ đồ chiến thuật"),
        gr.Slider(minimum=0.05, maximum=0.95, value=0.25, step=0.05, label="Ngưỡng Confidence (YOLO)"),
        gr.Slider(minimum=0.02, maximum=0.25, value=0.08, step=0.01, label="Ngưỡng tách tuyến dọc (y_gap)"),
        gr.Checkbox(value=True, label="Thủ môn nằm ở phía dưới ảnh (gk_at_bottom)"),
    ],
    outputs=[
        gr.Image(type="numpy", label="Kết quả nhận diện trực quan"),
        gr.Textbox(label="Tóm tắt sơ đồ"),
        gr.JSON(label="Chi tiết tọa độ & vai trò cầu thủ"),
    ],
    title="Association Football Tactical Diagram Analyzer",
    description="Phát hiện vị trí cầu thủ (YOLO11n) và suy luận sơ đồ chiến thuật (4-3-3, 4-4-2, 4-2-3-1...).",
)

if __name__ == "__main__":
    demo.launch()