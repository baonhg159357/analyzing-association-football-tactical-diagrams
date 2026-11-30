import os
import json
from generate_dataset import TacticsDatasetGenerator

class StatsBombETL:
    def __init__(self, raw_lineups_dir="dataset/raw/open-data-master/data/lineups", output_dir="dataset/synthetic"):
        self.raw_lineups_dir = raw_lineups_dir
        self.generator = TacticsDatasetGenerator(output_dir=output_dir)
        
        # Dictionary ánh xạ tên vị trí chuẩn của StatsBomb sang tọa độ (x, y) % trên sân
        # Gốc tọa độ (0,0) ở góc trên bên trái, (100,100) ở góc dưới bên phải
        self.position_mapping = {
            "Goalkeeper": (50, 90),
            "Right Back": (80, 75),
            "Right Center Back": (65, 75),
            "Center Back": (50, 75),
            "Left Center Back": (35, 75),
            "Left Back": (20, 75),
            "Right Wing Back": (85, 60),
            "Left Wing Back": (15, 60),
            "Right Defensive Midfield": (65, 60),
            "Central Defensive Midfield": (50, 60),
            "Left Defensive Midfield": (35, 60),
            "Right Midfield": (80, 50),
            "Right Center Midfield": (65, 50),
            "Central Midfield": (50, 50),
            "Left Center Midfield": (35, 50),
            "Left Midfield": (20, 50),
            "Right Attacking Midfield": (65, 35),
            "Center Attacking Midfield": (50, 35),
            "Left Attacking Midfield": (35, 35),
            "Right Wing": (85, 25),
            "Left Wing": (15, 25),
            "Right Center Forward": (60, 20),
            "Striker": (50, 20),
            "Center Forward": (50, 20),
            "Left Center Forward": (40, 20),
        }

    def get_starting_xi_position(self, player_positions):
        """Lọc ra tên vị trí trong đội hình xuất phát (Starting XI)"""
        for pos in player_positions:
            if pos.get("start_reason") == "Starting XI":
                return pos.get("position")
        return None

    def process_all_lineups(self):
        """Quét toàn bộ file JSON lineup, trích xuất và sinh dataset tự động hàng loạt"""
        if not os.path.exists(self.raw_lineups_dir):
            print(f"Thư mục {self.raw_lineups_dir} không tồn tại. Hãy đảm bảo đã chạy script tải dữ liệu thô.")
            return

        json_files = [f for f in os.listdir(self.raw_lineups_dir) if f.endswith('.json')]
        print(f"Tìm thấy {len(json_files)} file lineup trận đấu. Bắt đầu xử lý ETL...")

        success_count = 0
        for file_name in json_files:
            file_path = os.path.join(self.raw_lineups_dir, file_name)
            match_id = file_name.split('.')[0]
            
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    teams_lineups = json.load(f)
                
                # Mỗi file lineup thường chứa dữ liệu của các đội trong trận
                for team_idx, team_data in enumerate(teams_lineups):
                    team_name = team_data.get("team_name", "Unknown")
                    players = team_data.get("lineup", [])
                    
                    formatted_players = []
                    for player in players:
                        pos_name = self.get_starting_xi_position(player.get("positions", []))
                        if pos_name and pos_name in self.position_mapping:
                            x, y = self.position_mapping[pos_name]
                            # Lấy tên họ (từ cuối) hoặc tên đầy đủ gọn gàng để hiển thị
                            short_name = player.get("player_name", "Player").split()[-1]
                            formatted_players.append({
                                'name': short_name,
                                'number': player.get("jersey_number", 0),
                                'x': x,
                                'y': y
                            })
                    
                    # Nếu thu thập đủ từ 11 cầu thủ xuất phát trở lên, tiến hành render ảnh sơ đồ
                    if len(formatted_players) >= 11:
                        sample_id = f"{match_id}_t{team_idx}"
                        # Gọi generator để tạo ảnh và nhãn YOLO tương ứng
                        self.generator.generate_sample(
                            sample_id=sample_id, 
                            formation_name="starting_xi", 
                            players_data=formatted_players[:11]
                        )
                        success_count += 1
            except Exception as e:
                print(f"Lỗi khi xử lý file {file_name}: {e}")
                
        print(f"Hoàn thành! Đã sinh thành công {success_count} mẫu sơ đồ chiến thuật thực tế vào thư mục dataset/synthetic/")

if __name__ == "__main__":
    etl = StatsBombETL()
    etl.process_all_lineups()