import os
import cv2
import numpy as np

class TacticsDatasetGenerator:
    def __init__(self, output_dir="dataset/synthetic"):
        self.img_width = 800
        self.img_height = 1000  # Khổ dọc giống sơ đồ chiến thuật trên di động/web
        self.output_dir = output_dir
        
        self.images_dir = os.path.join(output_dir, "images")
        self.labels_dir = os.path.join(output_dir, "labels")
        
        os.makedirs(self.images_dir, exist_ok=True)
        os.makedirs(self.labels_dir, exist_ok=True)

    def draw_pitch(self):
        """Vẽ mặt sân bóng đá 2D chuẩn hóa"""
        pitch = np.ones((self.img_height, self.img_width, 3), dtype=np.uint8) * np.array([34, 139, 34], dtype=np.uint8) # BGR: Forest Green
        
        # Viền ngoài sân
        cv2.rectangle(pitch, (50, 50), (self.img_width - 50, self.img_height - 50), (255, 255, 255), 3)
        # Vạch giữa sân
        cv2.line(pitch, (50, self.img_height // 2), (self.img_width - 50, self.img_height // 2), (255, 255, 255), 2)
        # Vòng tròn giữa sân
        cv2.circle(pitch, (self.img_width // 2, self.img_height // 2), 80, (255, 255, 255), 2)
        
        # Vòng cấm địa phía trên
        cv2.rectangle(pitch, (250, 50), (self.img_width - 250, 200), (255, 255, 255), 2)
        # Vòng cấm địa phía dưới
        cv2.rectangle(pitch, (250, self.img_height - 200), (self.img_width - 250, self.img_height - 50), (255, 255, 255), 2)
        
        return pitch

    def generate_sample(self, sample_id, formation_name, players_data):
        pitch = self.draw_pitch()
        yolo_labels = []
        node_radius = 30

        for p in players_data:
            px = int(p['x'] / 100.0 * self.img_width)
            py = int(p['y'] / 100.0 * self.img_height)
            
            # Vẽ node cầu thủ
            cv2.circle(pitch, (px, py), node_radius, (255, 255, 255), -1)
            cv2.circle(pitch, (px, py), node_radius, (0, 0, 0), 2)
            
            # Vẽ số áo
            text_num = str(p['number'])
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            thickness = 2
            text_size = cv2.getTextSize(text_num, font, font_scale, thickness)[0]
            text_x = px - text_size[0] // 2
            text_y = py + text_size[1] // 2
            cv2.putText(pitch, text_num, (text_x, text_y), font, font_scale, (0, 0, 0), thickness)
            
            # Vẽ tên cầu thủ
            text_name = p['name']
            name_size = cv2.getTextSize(text_name, font, 0.4, 1)[0]
            name_x = px - name_size[0] // 2
            name_y = py + node_radius + 18
            cv2.putText(pitch, text_name, (name_x, name_y), font, 0.4, (255, 255, 255), 1)

            # Tọa độ YOLO
            box_w = (node_radius * 2) / self.img_width
            box_h = ((node_radius * 2) + 25) / self.img_height 
            x_center = px / self.img_width
            y_center = (py + 10) / self.img_height
            
            class_id = 0 
            yolo_labels.append(f"{class_id} {x_center:.6f} {y_center:.6f} {box_w:.6f} {box_h:.6f}")

        # Lưu file ảnh và nhãn
        img_filename = f"formation_{sample_id}_{formation_name}.jpg"
        cv2.imwrite(os.path.join(self.images_dir, img_filename), pitch)

        txt_filename = f"formation_{sample_id}_{formation_name}.txt"
        with open(os.path.join(self.labels_dir, txt_filename), "w") as f:
            f.write("\n".join(yolo_labels))

if __name__ == "__main__":
    generator = TacticsDatasetGenerator(output_dir="dataset/synthetic")
    
    sample_players = [
        {'name': 'Raya', 'number': 1, 'x': 50, 'y': 90},
        {'name': 'Timber', 'number': 12, 'x': 80, 'y': 75},
        {'name': 'Saliba', 'number': 2, 'x': 60, 'y': 75},
        {'name': 'Gabriel', 'number': 6, 'x': 40, 'y': 75},
        {'name': 'Calafiori', 'number': 33, 'x': 20, 'y': 75},
        {'name': 'Zubimendi', 'number': 36, 'x': 70, 'y': 55},
        {'name': 'Odegaard', 'number': 8, 'x': 50, 'y': 50},
        {'name': 'Rice', 'number': 41, 'x': 30, 'y': 55},
        {'name': 'Saka', 'number': 7, 'x': 80, 'y': 25},
        {'name': 'Havertz', 'number': 29, 'x': 50, 'y': 20},
        {'name': 'Trossard', 'number': 19, 'x': 20, 'y': 25}
    ]
    
    for i in range(100):
        generator.generate_sample(sample_id=i, formation_name="4-3-3", players_data=sample_players)
        
    print("Đã sinh thành công tập dữ liệu Synthetic Dataset chuẩn định dạng YOLO bên trong thư mục dataset/synthetic!")