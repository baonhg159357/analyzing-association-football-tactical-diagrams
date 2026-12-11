import shutil
import random
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def reset_splits(images_dir: Path, labels_dir: Path) -> None:
    """Đưa toàn bộ ảnh/nhãn từ các thư mục split cũ (train/val/test) về lại images/ và labels/, đồng thời xóa .cache."""
    for split in ["train", "val", "test"]:
        img_split = images_dir / split
        lbl_split = labels_dir / split

        if img_split.exists():
            for f in img_split.iterdir():
                if f.is_file():
                    shutil.move(str(f), str(images_dir / f.name))
            shutil.rmtree(img_split, ignore_errors=True)

        if lbl_split.exists():
            for f in lbl_split.iterdir():
                if f.is_file():
                    shutil.move(str(f), str(labels_dir / f.name))
            shutil.rmtree(lbl_split, ignore_errors=True)

    for cache_file in labels_dir.glob("*.cache"):
        cache_file.unlink(missing_ok=True)


def migrate_src_dataset_to_root(
    legacy_dir: Path,
    target_images_dir: Path,
    target_labels_dir: Path,
) -> int:
    """Di chuyển cặp ảnh + nhãn từ src/dataset/synthetic/ sang dataset/synthetic/ nếu còn sót."""
    legacy_images_dir = legacy_dir / "images"
    legacy_labels_dir = legacy_dir / "labels"

    if not legacy_images_dir.exists() or not legacy_labels_dir.exists():
        return 0

    label_map = {
        lbl.stem: lbl
        for lbl in legacy_labels_dir.rglob("*.txt")
        if lbl.is_file()
    }

    moved_count = 0
    for img_path in list(legacy_images_dir.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
            continue

        lbl_path = label_map.get(img_path.stem)
        if lbl_path is None or not lbl_path.exists():
            continue

        shutil.move(str(img_path), str(target_images_dir / img_path.name))
        shutil.move(str(lbl_path), str(target_labels_dir / lbl_path.name))
        moved_count += 1

    if moved_count > 0:
        for cache_file in legacy_labels_dir.rglob("*.cache"):
            cache_file.unlink(missing_ok=True)
        shutil.rmtree(legacy_dir, ignore_errors=True)
        if legacy_dir.parent.exists() and not any(legacy_dir.parent.iterdir()):
            legacy_dir.parent.rmdir()

    return moved_count


def get_valid_image_names(images_dir: Path, labels_dir: Path) -> list[str]:
    """Lấy danh sách tên file ảnh có file nhãn .txt tương ứng."""
    return sorted([
        f.name for f in images_dir.iterdir()
        if f.is_file()
        and f.suffix.lower() in IMAGE_EXTS
        and (labels_dir / f"{f.stem}.txt").exists()
    ])


def split_yolo_dataset(
    base_dir: str = "dataset/synthetic",
    legacy_rel_dir: str = "src/dataset/synthetic",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    max_samples: int | None = None,
    seed: int = 42,
) -> None:
    if round(train_ratio + val_ratio + test_ratio, 5) != 1.0:
        raise ValueError("Tổng train_ratio + val_ratio + test_ratio phải bằng 1.0!")

    base_path = (PROJECT_ROOT / base_dir).resolve()
    legacy_path = (PROJECT_ROOT / legacy_rel_dir).resolve()

    images_dir = base_path / "images"
    labels_dir = base_path / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    reset_splits(images_dir, labels_dir)
    all_images = get_valid_image_names(images_dir, labels_dir)

    if len(all_images) == 0 and legacy_path.exists():
        moved = migrate_src_dataset_to_root(
            legacy_dir=legacy_path,
            target_images_dir=images_dir,
            target_labels_dir=labels_dir,
        )
        print(f"[INFO] Đã move {moved} cặp ảnh + nhãn về thư mục gốc.")
        all_images = get_valid_image_names(images_dir, labels_dir)

    total_available = len(all_images)
    if total_available == 0:
        raise RuntimeError(f"Không tìm thấy cặp ảnh + nhãn hợp lệ nào trong {base_path}!")

    rng = random.Random(seed)
    rng.shuffle(all_images)

    selected_images = (
        all_images[:max_samples]
        if (max_samples is not None and max_samples < total_available)
        else all_images
    )

    n_total = len(selected_images)
    n_train = int(n_total * train_ratio)

    if test_ratio > 0:
        n_val = int(n_total * val_ratio)
        train_images = selected_images[:n_train]
        val_images = selected_images[n_train : n_train + n_val]
        test_images = selected_images[n_train + n_val :]
    else:
        train_images = selected_images[:n_train]
        val_images = selected_images[n_train:]
        test_images = []

    splits = [("train", train_images), ("val", val_images)]
    if test_images:
        splits.append(("test", test_images))

    for split_name, img_list in splits:
        (images_dir / split_name).mkdir(parents=True, exist_ok=True)
        (labels_dir / split_name).mkdir(parents=True, exist_ok=True)

        for img_name in img_list:
            stem = Path(img_name).stem
            shutil.move(str(images_dir / img_name), str(images_dir / split_name / img_name))
            shutil.move(str(labels_dir / f"{stem}.txt"), str(labels_dir / split_name / f"{stem}.txt"))

    print(f"Thư mục dataset: {base_path}")
    print(f"Tổng số mẫu đã chia: {n_total} / {total_available} mẫu khả dụng")
    print(f" - Train ({train_ratio:.0%}): {len(train_images)} mẫu")
    print(f" - Val   ({val_ratio:.0%}): {len(val_images)} mẫu")
    if test_images:
        print(f" - Test  ({test_ratio:.0%}): {len(test_images)} mẫu")


if __name__ == "__main__":
    # Chia toàn bộ dataset (max_samples=None) theo tỷ lệ 70% train / 15% val / 15% test
    split_yolo_dataset(
        base_dir="dataset/synthetic",
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        max_samples=None,
        seed=42,
    )