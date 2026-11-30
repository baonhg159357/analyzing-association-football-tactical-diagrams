import os
import shutil
import random

def split_yolo_dataset(base_dir="dataset/synthetic", train_ratio=0.8):
    images_dir = os.path.join(base_dir, "images")
    labels_dir = os.path.join(base_dir, "labels")
    
    # Tạo cấu trúc thư mục train/val cho images và labels
    for split in ["train", "val"]:
        os.makedirs(os.path.join(images_dir, split), exist_ok=True)
        os.makedirs(os.path.join(labels_dir, split), exist_ok=True)
        
    # Lấy danh sách tất cả các file ảnh (.jpg)
    all_images = [f for f in os.listdir(images_dir) if f.endswith('.jpg')]
    
    if not all_images:
        print("Không tìm thấy file ảnh nào trong thư mục images!")
        return

    # Xáo trộn ngẫu nhiên danh sách ảnh
    random.seed(42)  # Đảm bảo tính lặp lại kết quả
    random.shuffle(all_images)
    
    split_index = int(len(all_images) * train_ratio)
    train_images = all_images[:split_index]
    val_images = all_images[split_index:]
    
    def move_files(image_list, split_name):
        for img_name in image_list:
            base_name = os.path.splitext(img_name)[0]
            txt_name = base_name + ".txt"
            
            # Đường dẫn nguồn
            src_img = os.path.join(images_dir, img_name)
            src_lbl = os.path.join(labels_dir, txt_name)
            
            # Đường dẫn đích
            dst_img = os.path.join(images_dir, split_name, img_name)
            dst_lbl = os.path.join(labels_dir, split_name, txt_name)
            
            # Di chuyển ảnh
            if os.path.exists(src_img):
                shutil.move(src_img, dst_img)
            
            # Di chuyển file nhãn tương ứng (nếu có)
            if os.path.exists(src_lbl):
                shutil.move(src_lbl, dst_lbl)

    print(f"Tổng số lượng mẫu: {len(all_images)}")
    print(f"Đang chuyển {len(train_images)} mẫu vào tập train...")
    move_files(train_images, "train")
    
    print(f"Đang chuyển {len(val_images)} mẫu vào tập val...")
    move_files(val_images, "val")
    
    print("Hoàn tất chia tập dữ liệu train/val thành công!")

if __name__ == "__main__":
    split_yolo_dataset()