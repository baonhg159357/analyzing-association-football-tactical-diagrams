import csv
import json
import os
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import torch
from ultralytics import YOLO

try:
    from src.report_generator import generate_training_report
except ImportError:
    from report_generator import generate_training_report


def get_project_root() -> Path:
    """Luôn xác định đúng thư mục gốc dự án dựa trên vị trí của file src/train.py."""
    project_root = Path(__file__).resolve().parent.parent
    if (project_root / "data.yaml").exists():
        return project_root

    current = Path.cwd().resolve()
    for candidate in [current, *current.parents]:
        if (candidate / "data.yaml").exists():
            return candidate
    return project_root


def resolve_device(preferred_device: str = "auto") -> str:
    """Kiểm tra GPU CUDA khả dụng; tự động fallback sang CPU nếu mất kết nối driver."""
    if preferred_device != "auto":
        return preferred_device

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"[DEVICE] Sử dụng GPU CUDA:0 -> {gpu_name} ({vram_gb:.1f} GB VRAM)")
        return "0"

    print("[DEVICE WARN] Không phát hiện CUDA GPU, chuyển sang chạy trên CPU.")
    return "cpu"


def find_latest_run_dir(project_root: Path) -> Path:
    """Tự động tìm thư mục kết quả train mới nhất có chứa weights/best.pt."""
    search_bases = [
        project_root / "models",
        project_root / "runs" / "detect" / "models",
    ]
    candidates: list[Path] = []
    for base in search_bases:
        if base.exists():
            for best_file in base.rglob("weights/best.pt"):
                candidates.append(best_file.parent.parent)

    if not candidates:
        raise FileNotFoundError("Không tìm thấy thư mục train nào chứa weights/best.pt!")

    return max(candidates, key=lambda p: p.stat().st_mtime)


def extract_best_metrics(save_dir: Path) -> dict:
    """Đọc các chỉ số đánh giá tốt nhất từ results.csv (nếu có)."""
    csv_path = save_dir / "results.csv"
    if not csv_path.exists():
        return {}

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = [{k.strip(): v.strip() for k, v in row.items()} for row in reader]

    if not rows:
        return {}

    best_row = max(rows, key=lambda r: float(r.get("metrics/mAP50-95(B)", 0.0)))
    return {
        "best_epoch": int(float(best_row.get("epoch", 0))),
        "precision": round(float(best_row.get("metrics/precision(B)", 0.0)), 4),
        "recall": round(float(best_row.get("metrics/recall(B)", 0.0)), 4),
        "mAP50": round(float(best_row.get("metrics/mAP50(B)", 0.0)), 4),
        "mAP50_95": round(float(best_row.get("metrics/mAP50-95(B)", 0.0)), 4),
    }


def track_file_with_dvc(target_path: Path, project_root: Path) -> None:
    """Track file artifact bằng DVC."""
    if not (project_root / ".dvc").exists():
        print("[WARN] Chưa khởi tạo DVC (.dvc không tồn tại). Bỏ qua bước dvc add.")
        return

    rel_target = target_path.relative_to(project_root).as_posix()
    result = subprocess.run(
        ["dvc", "add", rel_target],
        cwd=project_root,
        capture_output=True,
        text=True,
    )

    if result.returncode == 0:
        print(f"[DVC] Đã track '{rel_target}' -> tạo '{rel_target}.dvc'")
    else:
        err_msg = (result.stderr or result.stdout).strip()
        print(f"[DVC ERROR] Không thể track '{rel_target}': {err_msg}")
        if "is git-ignored" in err_msg:
            print(
                "[GỢI Ý] Mở .gitignore và đảm bảo bạn chỉ ignore 'models/*.pt' chứ không ignore cả thư mục 'models/'."
            )


def save_and_track_model(
    save_dir: Path | None = None,
    project_root: Path | None = None,
    export_onnx: bool = True,
    imgsz: int = 640,
    track_dvc: bool = True,
) -> Path:
    """
    Lưu trữ, gắn phiên bản, xuất metadata và track DVC cho model sau khi train:
      1. Copy weights/best.pt -> models/best.pt (bản chuẩn phục vụ inference/API).
      2. Copy weights/best.pt -> models/<run_name>_best.pt (bản lưu vết thí nghiệm).
      3. Xuất models/model_metadata.json lưu thông tin run & metrics.
      4. (Tùy chọn) Export sang ONNX (models/best.onnx) để tối ưu deploy.
      5. Chạy `dvc add` cho models/best.pt (và models/best.onnx nếu có).
    """
    root = project_root or get_project_root()
    run_dir = save_dir or find_latest_run_dir(root)
    source_best = run_dir / "weights" / "best.pt"

    if not source_best.exists():
        raise FileNotFoundError(f"Không tìm thấy best.pt tại: {source_best}")

    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    run_name = run_dir.name
    canonical_pt = models_dir / "best.pt"
    versioned_pt = models_dir / f"{run_name}_best.pt"

    shutil.copy2(source_best, canonical_pt)
    shutil.copy2(source_best, versioned_pt)
    print(f"[SAVE] Đã lưu model chuẩn:    {canonical_pt}")
    print(f"[SAVE] Đã lưu bản thí nghiệm: {versioned_pt}")

    metrics = extract_best_metrics(run_dir)
    metadata = {
        "run_name": run_name,
        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source_weights": str(source_best.relative_to(root).as_posix())
        if source_best.is_relative_to(root)
        else str(source_best),
        "canonical_model": "models/best.pt",
        "metrics": metrics,
    }
    metadata_path = models_dir / "model_metadata.json"
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SAVE] Đã xuất metadata:      {metadata_path}")

    onnx_path: Path | None = None
    if export_onnx:
        try:
            exported = YOLO(str(canonical_pt)).export(format="onnx", imgsz=imgsz, simplify=False)
            onnx_path = Path(exported)
            print(f"[EXPORT] Đã xuất ONNX:        {onnx_path}")
        except Exception as exc:
            print(f"[EXPORT WARN] Bỏ qua xuất ONNX do lỗi: {exc}")

    if track_dvc:
        track_file_with_dvc(canonical_pt, root)
        if onnx_path and onnx_path.exists():
            track_file_with_dvc(onnx_path, root)

    return canonical_pt


def train_model(
    data_yaml: str = "data.yaml",
    model_name: str = "yolo11n.pt",
    epochs: int = 25,
    imgsz: int = 640,
    batch: int = 8,
    workers: int = 0,
    device: str = "auto",
    run_name: str = "full_starting_xi",
    export_onnx: bool = True,
):
    project_root = get_project_root()
    os.chdir(project_root)

    selected_device = resolve_device(device)
    abs_project_dir = (project_root / "models").resolve()
    abs_data_yaml = (project_root / data_yaml).resolve()

    print(
        f"[CONFIG] run_name={run_name} | epochs={epochs} | batch={batch} | "
        f"imgsz={imgsz} | workers={workers} | device={selected_device}"
    )

    model = YOLO(model_name)
    results = model.train(
        data=str(abs_data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        workers=workers,
        device=selected_device,
        project=str(abs_project_dir),
        name=run_name,
    )

    save_dir = Path(results.save_dir)

    # 1. Lưu model, xuất metadata, ONNX và track DVC
    save_and_track_model(
        save_dir=save_dir,
        project_root=project_root,
        export_onnx=export_onnx,
        imgsz=imgsz,
        track_dvc=True,
    )

    # 2. Xuất báo cáo huấn luyện (.txt & .docx)
    docs_dir = project_root / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    generate_training_report(
        run_dir=str(save_dir),
        output_txt=str(docs_dir / f"{save_dir.name}_report.txt"),
        output_docx=str(docs_dir / f"{save_dir.name}_report.docx"),
    )


if __name__ == "__main__":
    train_model()