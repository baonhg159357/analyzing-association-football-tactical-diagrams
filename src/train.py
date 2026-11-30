import os
import shutil
import subprocess
from pathlib import Path
from ultralytics import YOLO
from report_generator import generate_training_report


def get_project_root() -> Path:
    """Xác định thư mục gốc dự án (chứa data.yaml hoặc thư mục src)."""
    current = Path.cwd().resolve()
    if (current / "data.yaml").exists():
        return current
    if current.name == "src" and (current.parent / "data.yaml").exists():
        return current.parent
    return current


def copy_best_weights(save_dir: Path, project_root: Path, run_name: str) -> list[Path]:
    """Copy best.pt từ thư mục run của Ultralytics về thư mục models/ tại gốc dự án."""
    source_best = save_dir / "weights" / "best.pt"
    if not source_best.exists():
        raise FileNotFoundError(f"Không tìm thấy file best.pt tại: {source_best}")

    target_models_dir = project_root / "models"
    target_models_dir.mkdir(parents=True, exist_ok=True)

    # 1. File chuẩn phục vụ inference / serving nhanh
    canonical_target = target_models_dir / "best.pt"
    shutil.copy2(source_best, canonical_target)

    # 2. File có gắn tên lần chạy để lưu vết từng thí nghiệm
    versioned_target = target_models_dir / f"{run_name}_best.pt"
    shutil.copy2(source_best, versioned_target)

    print(f"[INFO] Đã copy best.pt -> {canonical_target}")
    print(f"[INFO] Đã copy bản lưu vết -> {versioned_target}")
    return [canonical_target, versioned_target]


def track_model_with_dvc(target_path: Path, project_root: Path) -> None:
    """Track file model bằng DVC từ thư mục gốc dự án."""
    dvc_dir = project_root / ".dvc"
    if not dvc_dir.exists():
        print("[WARN] Chưa khởi tạo DVC tại thư mục gốc (.dvc không tồn tại). Bỏ qua bước dvc add.")
        return

    rel_target = target_path.relative_to(project_root).as_posix()

    # Thử chạy dvc add thông thường trước; nếu vướng git-ignored thì dùng --no-check
    cmd = ["dvc", "add", rel_target]
    result = subprocess.run(cmd, cwd=project_root, capture_output=True, text=True)

    if result.returncode != 0 and "git-ignored" in (result.stderr + result.stdout):
        print(f"[INFO] '{rel_target}' nằm trong .gitignore, thử lại với cờ --no-check...")
        cmd = ["dvc", "add", rel_target, "--no-check"]
        result = subprocess.run(cmd, cwd=project_root, capture_output=True, text=True)

    if result.returncode == 0:
        print(f"[SUCCESS] Đã track '{rel_target}' bằng DVC (tạo file {rel_target}.dvc).")
        if result.stdout.strip():
            print(result.stdout.strip())
    else:
        print(f"[ERROR] Lỗi khi chạy DVC cho '{rel_target}':")
        print(result.stderr.strip() or result.stdout.strip())


def train_baseline(
    data_yaml: str = "data.yaml",
    model_name: str = "yolo11n.pt",
    epochs: int = 25,
    imgsz: int = 640,
    batch: int = 8,
    workers: int = 0,
    project_out: str = "models",
    run_name: str = "baseline_starting_xi",
    dvc_track_file: str = "models/best.pt",
):
    project_root = get_project_root()
    os.chdir(project_root)

    # Dùng đường dẫn tuyệt đối cho project để Ultralytics luôn ghi vào đúng models/ của dự án hiện tại
    abs_project_dir = (project_root / project_out).resolve()
    abs_data_yaml = (project_root / data_yaml).resolve()

    model = YOLO(model_name)
    results = model.train(
        data=str(abs_data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        workers=workers,
        project=str(abs_project_dir),
        name=run_name,
    )

    save_dir = Path(results.save_dir)
    actual_run_name = save_dir.name  # Ví dụ: baseline_starting_xi-5 nếu tự tăng hậu tố

    # 1. Copy best.pt về thư mục models/ tại gốc dự án
    copy_best_weights(save_dir=save_dir, project_root=project_root, run_name=actual_run_name)

    # 2. Track model bằng DVC
    model_to_track = (project_root / dvc_track_file).resolve()
    if model_to_track.exists():
        track_model_with_dvc(target_path=model_to_track, project_root=project_root)

    # 3. Xuất báo cáo huấn luyện
    generate_training_report(
        run_dir=str(save_dir),
        output_txt=str(project_root / "docs" / f"{actual_run_name}_report.txt"),
        output_docx=str(project_root / "docs" / f"{actual_run_name}_report.docx"),
    )


if __name__ == "__main__":
    train_baseline()