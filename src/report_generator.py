import re
import yaml
import pandas as pd
from pathlib import Path
from datetime import datetime


def parse_yolo_raw_log(log_text: str) -> dict:
    """Bóc tách các thông tin cốt lõi từ chuỗi raw log của Ultralytics YOLO."""
    data = {
        "architecture": {},
        "dataset": {},
        "epochs": [],
        "final_val": {},
        "speed": {},
        "save_dir": "",
        "duration": "",
    }

    # 1. Kiến trúc mô hình
    arch_match = re.search(
        r"(YOLO\S+)\s+summary:\s+(\d+)\s+layers,\s+([\d,]+)\s+parameters,\s+([\d,]+)\s+gradients,\s+([\d.]+)\s+GFLOPs",
        log_text,
    )
    if arch_match:
        data["architecture"] = {
            "model": arch_match.group(1),
            "layers": arch_match.group(2),
            "parameters": arch_match.group(3),
            "gradients": arch_match.group(4),
            "gflops": arch_match.group(5),
        }

    # 2. Quy mô dữ liệu
    ds_match = re.search(
        r"Using\s+(\d+)\s+train,\s+(\d+)\s+val\s+images.*imgsz=(\d+)", log_text
    )
    if ds_match:
        data["dataset"] = {
            "train_images": int(ds_match.group(1)),
            "val_images": int(ds_match.group(2)),
            "imgsz": int(ds_match.group(3)),
        }

    # 3. Chi tiết từng epoch (train loss + val metrics)
    epoch_pattern = re.compile(
        r"(\d+)/(\d+)\s+([\d.]+G)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+\d+\s+\d+.*?"
        r"all\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)",
        re.DOTALL,
    )
    for m in epoch_pattern.finditer(log_text):
        data["epochs"].append({
            "epoch": int(m.group(1)),
            "total_epochs": int(m.group(2)),
            "gpu_mem": m.group(3),
            "box_loss": float(m.group(4)),
            "cls_loss": float(m.group(5)),
            "dfl_loss": float(m.group(6)),
            "val_images": int(m.group(7)),
            "val_instances": int(m.group(8)),
            "precision": float(m.group(9)),
            "recall": float(m.group(10)),
            "map50": float(m.group(11)),
            "map50_95": float(m.group(12)),
        })

    # 4. Thời gian & thư mục lưu kết quả
    dur_match = re.search(r"(\d+)\s+epochs completed in\s+([\d.]+)\s+hours", log_text)
    if dur_match:
        hours = float(dur_match.group(2))
        data["duration"] = f"{hours} giờ (~{hours * 60:.1f} phút)"

    save_match = re.search(r"Results saved to\s+(.+)", log_text)
    if save_match:
        data["save_dir"] = save_match.group(1).strip()

    # 5. Tốc độ suy luận cuối
    speed_match = re.search(
        r"Speed:\s+([\d.]+)ms preprocess,\s+([\d.]+)ms inference,\s+([\d.]+)ms loss,\s+([\d.]+)ms postprocess",
        log_text,
    )
    if speed_match:
        pre, inf, loss, post = map(float, speed_match.groups())
        total_ms = pre + inf + post
        data["speed"] = {
            "preprocess_ms": pre,
            "inference_ms": inf,
            "postprocess_ms": post,
            "total_ms": round(total_ms, 2),
            "fps": round(1000.0 / total_ms, 1) if total_ms > 0 else 0,
        }

    if data["epochs"]:
        data["final_val"] = data["epochs"][-1]

    return data


def generate_training_report(
    run_dir: str | None = None,
    raw_log_text: str | None = None,
    output_txt: str = "docs/training_report.txt",
    output_docx: str | None = "docs/training_report.docx",
):
    """
    Tạo báo cáo huấn luyện tự động từ thư mục run của Ultralytics (results.csv + args.yaml)
    hoặc từ chuỗi raw_log_text. Xuất ra file .txt và tùy chọn .docx.
    """
    lines = []
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines.append("=" * 72)
    lines.append("BÁO CÁO KẾT QUẢ HUẤN LUYỆN MÔ HÌNH YOLO (TRAINING REPORT)")
    lines.append(f"Thời gian xuất báo cáo: {now}")
    lines.append("=" * 72)

    df_epochs = None
    parsed = parse_yolo_raw_log(raw_log_text) if raw_log_text else {}

    # Ưu tiên đọc trực tiếp từ thư mục run nếu có (chính xác và đầy đủ nhất)
    if run_dir and Path(run_dir).exists():
        run_path = Path(run_dir)
        args_file = run_path / "args.yaml"
        csv_file = run_path / "results.csv"

        lines.append(f"\n[1] THƯ MỤC ARTIFACTS: {run_path.resolve()}")
        if args_file.exists():
            with open(args_file, "r", encoding="utf-8") as f:
                args = yaml.safe_load(f)
            lines.append(
                f"    - Model: {args.get('model')} | Epochs: {args.get('epochs')} | "
                f"Batch: {args.get('batch')} | Imgsz: {args.get('imgsz')} | Workers: {args.get('workers')}"
            )

        if csv_file.exists():
            df_epochs = pd.read_csv(csv_file)
            df_epochs.columns = [c.strip() for c in df_epochs.columns]

    # Nếu truyền raw_log_text
    if parsed.get("architecture"):
        arch = parsed["architecture"]
        lines.append("\n[2] KIẾN TRÚC MÔ HÌNH:")
        lines.append(
            f"    - {arch['model']}: {arch['layers']} layers | {arch['parameters']} params | {arch['gflops']} GFLOPs"
        )

    if parsed.get("dataset"):
        ds = parsed["dataset"]
        lines.append("\n[3] DỮ LIỆU HUẤN LUYỆN:")
        lines.append(
            f"    - Train: {ds['train_images']} ảnh | Val: {ds['val_images']} ảnh | Kích thước ảnh: {ds['imgsz']}x{ds['imgsz']}"
        )

    # Bảng tổng hợp theo epoch
    lines.append("\n[4] DIỄN BIẾN HUẤN LUYỆN QUA CÁC EPOCHS:")
    header = f"{'Epoch':>5} | {'BoxLoss':>8} | {'ClsLoss':>8} | {'DFLLoss':>8} | {'Prec':>6} | {'Recall':>6} | {'mAP50':>6} | {'mAP50-95':>8}"
    lines.append("-" * len(header))
    lines.append(header)
    lines.append("-" * len(header))

    if df_epochs is not None:
        for _, row in df_epochs.iterrows():
            lines.append(
                f"{int(row['epoch']):>5} | "
                f"{row['train/box_loss']:>8.4f} | "
                f"{row['train/cls_loss']:>8.4f} | "
                f"{row['train/dfl_loss']:>8.4f} | "
                f"{row['metrics/precision(B)']:>6.3f} | "
                f"{row['metrics/recall(B)']:>6.3f} | "
                f"{row['metrics/mAP50(B)']:>6.3f} | "
                f"{row['metrics/mAP50-95(B)']:>8.3f}"
            )
    elif parsed.get("epochs"):
        for ep in parsed["epochs"]:
            lines.append(
                f"{ep['epoch']:>5} | "
                f"{ep['box_loss']:>8.4f} | "
                f"{ep['cls_loss']:>8.4f} | "
                f"{ep['dfl_loss']:>8.4f} | "
                f"{ep['precision']:>6.3f} | "
                f"{ep['recall']:>6.3f} | "
                f"{ep['map50']:>6.3f} | "
                f"{ep['map50_95']:>8.3f}"
            )

    # Tổng kết cuối
    lines.append("\n[5] TỔNG KẾT ĐÁNH GIÁ (VALIDATION):")
    if parsed.get("duration"):
        lines.append(f"    - Thời gian hoàn thành: {parsed['duration']}")
    if parsed.get("final_val"):
        fv = parsed["final_val"]
        lines.append(
            f"    - Epoch cuối ({fv['epoch']}/{fv['total_epochs']}): "
            f"Precision = {fv['precision']}, Recall = {fv['recall']}, "
            f"mAP50 = {fv['map50']}, mAP50-95 = {fv['map50_95']}"
        )
    if parsed.get("speed"):
        sp = parsed["speed"]
        lines.append(
            f"    - Tốc độ trung bình/ảnh: {sp['total_ms']} ms "
            f"(Preprocess: {sp['preprocess_ms']}ms, Inference: {sp['inference_ms']}ms, Postprocess: {sp['postprocess_ms']}ms) "
            f"-> ~{sp['fps']} FPS"
        )
    if parsed.get("save_dir"):
        lines.append(f"    - Đường dẫn lưu kết quả: {parsed['save_dir']}")

    report_content = "\n".join(lines)

    # Xuất file .txt
    txt_path = Path(output_txt)
    txt_path.parent.mkdir(parents=True, exist_ok=True)
    txt_path.write_text(report_content, encoding="utf-8")
    print(f"Đã xuất báo cáo TXT tại: {txt_path}")

    # Xuất file .docx (nếu có cài python-docx)
    if output_docx:
        try:
            from docx import Document

            doc = Document()
            doc.add_heading("Báo cáo Kết quả Huấn luyện Mô hình YOLO", level=1)
            doc.add_paragraph(f"Thời gian xuất báo cáo: {now}")

            for line in lines[4:]:
                if line.startswith("["):
                    doc.add_heading(line, level=2)
                else:
                    p = doc.add_paragraph(line)
                    p.style.font.name = "Consolas"

            docx_path = Path(output_docx)
            docx_path.parent.mkdir(parents=True, exist_ok=True)
            doc.save(str(docx_path))
            print(f"Đã xuất báo cáo DOCX tại: {docx_path}")
        except ImportError:
            print("Chưa cài 'python-docx' (chạy `pip install python-docx` nếu muốn xuất thêm file .docx).")

    return report_content