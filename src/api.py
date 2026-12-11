from contextlib import asynccontextmanager
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import Response
from ultralytics import YOLO

try:
    from src.tactical_recognition import recognize_formation_from_boxes
except ImportError:
    from tactical_recognition import recognize_formation_from_boxes

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "best.pt"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"

LINE_COLORS_BGR = {
    "GK": (0, 215, 255),     # Vàng
    "DEF": (255, 144, 30),   # Xanh dương
    "MID": (50, 205, 50),    # Xanh lá
    "FWD": (60, 76, 231),    # Đỏ
    "UNKNOWN": (200, 200, 200),
}

model: YOLO | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    if not DEFAULT_MODEL_PATH.exists():
        raise RuntimeError(f"Không tìm thấy file model tại: {DEFAULT_MODEL_PATH}")
    model = YOLO(str(DEFAULT_MODEL_PATH))
    yield
    model = None


app = FastAPI(
    title="Association Football Tactical Diagram API",
    description="Dịch vụ phát hiện vị trí cầu thủ (YOLO11n) và suy luận sơ đồ chiến thuật.",
    version="1.1.0",
    lifespan=lifespan,
)


def _decode_image(raw_bytes: bytes) -> np.ndarray:
    np_arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="File tải lên không phải định dạng ảnh hợp lệ.")
    return image


def _infer_and_recognize(
    image: np.ndarray,
    conf: float,
    imgsz: int,
    gk_at_bottom: bool,
    y_gap_threshold: float,
) -> dict[str, Any]:
    if model is None:
        raise HTTPException(status_code=503, detail="Model chưa sẵn sàng.")

    height, width = image.shape[:2]
    results = model.predict(source=image, conf=conf, imgsz=imgsz, verbose=False)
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

    return {
        "image_size": {"width": width, "height": height},
        "inference_params": {
            "conf": conf,
            "imgsz": imgsz,
            "gk_at_bottom": gk_at_bottom,
            "y_gap_threshold": y_gap_threshold,
        },
        "recognition": recognition,
    }


@app.get("/health")
def health_check() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "model_path": str(DEFAULT_MODEL_PATH.relative_to(PROJECT_ROOT).as_posix()),
    }


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    if not METADATA_PATH.exists():
        return {"model_path": str(DEFAULT_MODEL_PATH), "metadata": None}
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


@app.post("/predict")
async def predict_tactical_diagram(
    file: UploadFile = File(...),
    conf: float = Query(default=0.25, ge=0.05, le=0.95, description="Ngưỡng confidence YOLO"),
    imgsz: int = Query(default=640, ge=320, le=1280, description="Kích thước ảnh đầu vào"),
    gk_at_bottom: bool = Query(default=True, description="True nếu thủ môn ở phía dưới ảnh"),
    y_gap_threshold: float = Query(
        default=0.08, ge=0.02, le=0.25, description="Ngưỡng tách tuyến theo trục dọc (chuẩn hóa)"
    ),
) -> dict[str, Any]:
    image = _decode_image(await file.read())
    output = _infer_and_recognize(
        image=image,
        conf=conf,
        imgsz=imgsz,
        gk_at_bottom=gk_at_bottom,
        y_gap_threshold=y_gap_threshold,
    )
    return {"filename": file.filename, **output}


@app.post("/predict/visual")
async def visualize_tactical_diagram(
    file: UploadFile = File(...),
    conf: float = Query(default=0.25, ge=0.05, le=0.95),
    imgsz: int = Query(default=640, ge=320, le=1280),
    gk_at_bottom: bool = Query(default=True),
    y_gap_threshold: float = Query(default=0.08, ge=0.02, le=0.25),
) -> Response:
    """Trả về ảnh PNG đã vẽ khung bao, nhãn tuyến, vai trò và tên sơ đồ suy luận."""
    image = _decode_image(await file.read())
    output = _infer_and_recognize(
        image=image,
        conf=conf,
        imgsz=imgsz,
        gk_at_bottom=gk_at_bottom,
        y_gap_threshold=y_gap_threshold,
    )
    rec = output["recognition"]
    canvas = image.copy()

    for node in rec["nodes"]:
        x1, y1, x2, y2 = int(node["x1"]), int(node["y1"]), int(node["x2"]), int(node["y2"])
        color = LINE_COLORS_BGR.get(node["line"], (200, 200, 200))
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

    banner = f"Formation: {rec['formation']} | Nodes: {rec['total_detected']}/11"
    cv2.rectangle(canvas, (10, 10), (10 + len(banner) * 11, 42), (20, 20, 20), -1)
    cv2.putText(canvas, banner, (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

    ok, encoded = cv2.imencode(".png", canvas)
    if not ok:
        raise HTTPException(status_code=500, detail="Không thể mã hóa ảnh kết quả.")

    return Response(content=encoded.tobytes(), media_type="image/png")