import json
from pathlib import Path
from typing import Dict, Any, List, Tuple


# Ánh xạ tên vị trí StatsBomb -> (tuyến chuẩn hóa, vai trò rút gọn)
POSITION_MAPPING: Dict[str, Tuple[str, str]] = {
    "Goalkeeper": ("GK", "GK"),
    "Right Back": ("DEF", "RB"),
    "Right Center Back": ("DEF", "CB"),
    "Center Back": ("DEF", "CB"),
    "Left Center Back": ("DEF", "CB"),
    "Left Back": ("DEF", "LB"),
    "Right Wing Back": ("DEF", "RWB"),
    "Left Wing Back": ("DEF", "LWB"),
    "Right Defensive Midfielder": ("MID", "CDM"),
    "Center Defensive Midfielder": ("MID", "CDM"),
    "Left Defensive Midfielder": ("MID", "CDM"),
    "Right Center Midfielder": ("MID", "CM"),
    "Center Midfielder": ("MID", "CM"),
    "Left Center Midfielder": ("MID", "CM"),
    "Right Midfielder": ("MID", "RM"),
    "Left Midfielder": ("MID", "LM"),
    "Center Attacking Midfielder": ("MID", "CAM"),
    "Right Attacking Midfielder": ("MID", "CAM"),
    "Left Attacking Midfielder": ("MID", "CAM"),
    "Right Wing": ("FWD", "RW"),
    "Right Center Forward": ("FWD", "ST"),
    "Striker": ("FWD", "ST"),
    "Left Center Forward": ("FWD", "ST"),
    "Left Wing": ("FWD", "LW"),
}


def map_statsbomb_position(position_name: str) -> Tuple[str, str]:
    """Chuẩn hóa vị trí StatsBomb về (line, role)."""
    if position_name in POSITION_MAPPING:
        return POSITION_MAPPING[position_name]
    lower = (position_name or "").lower()
    if "goal" in lower or "gk" in lower:
        return ("GK", "GK")
    if "back" in lower or "defender" in lower:
        return ("DEF", "CB")
    if "mid" in lower:
        return ("MID", "CM")
    if "wing" in lower or "forward" in lower or "striker" in lower:
        return ("FWD", "ST")
    return ("MID", "CM")


def infer_ground_truth_formation(players_gt: List[Dict[str, Any]]) -> Tuple[str, List[int]]:
    """
    Suy luận sơ đồ ground-truth (vd: '4-3-3') từ danh sách cầu thủ outfield (loại GK).
    Giữ thứ tự từ tuyến phòng ngự gần khung thành nhất đến tuyến tấn công xa nhất.
    """
    outfield = [p for p in players_gt if p.get("line") != "GK"]
    if not outfield:
        return "UNKNOWN", []

    # Nếu có yc chuẩn hóa (0..1 với GK ở gần 1.0 hoặc 0.0), sắp xếp theo độ xa khung thành GK
    gk_list = [p for p in players_gt if p.get("line") == "GK"]
    gk_yc = gk_list[0]["yc"] if gk_list else None

    if gk_yc is not None:
        # Sắp xếp từ gần GK nhất (hàng thủ) -> xa GK nhất (hàng công)
        outfield_sorted = sorted(outfield, key=lambda p: abs(p["yc"] - gk_yc))
    else:
        outfield_sorted = outfield

    # Gom theo line liên tiếp hoặc đếm theo nhóm tuyến DEF -> MID -> FWD
    line_order = ["DEF", "MID", "FWD"]
    counts: List[int] = []
    for line_name in line_order:
        c = sum(1 for p in outfield_sorted if p.get("line") == line_name)
        if c > 0:
            counts.append(c)

    formation_str = "-".join(str(x) for x in counts) if counts else "UNKNOWN"
    return formation_str, counts


def build_ground_truth_record(
    sample_id: str,
    match_id: Any,
    team_id: Any,
    team_name: str,
    starting_xi_items: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Tạo bản ghi ground-truth đầy đủ cho một sơ đồ Starting XI.
    Mỗi phần tử trong starting_xi_items cần có: player_name, jersey_number, position, xc, yc.
    """
    players_gt: List[Dict[str, Any]] = []
    for idx, item in enumerate(starting_xi_items):
        pos_raw = item.get("position", "")
        line, role = map_statsbomb_position(pos_raw)
        players_gt.append({
            "idx": idx,
            "player_name": item.get("player_name", ""),
            "jersey_number": item.get("jersey_number"),
            "raw_position": pos_raw,
            "line": line,
            "role": role,
            "xc": round(float(item.get("xc", 0.0)), 4),
            "yc": round(float(item.get("yc", 0.0)), 4),
        })

    gt_formation, gt_line_counts = infer_ground_truth_formation(players_gt)

    return {
        "sample_id": sample_id,
        "match_id": match_id,
        "team_id": team_id,
        "team_name": team_name,
        "expected_nodes": len(players_gt),
        "gt_formation": gt_formation,
        "gt_line_counts": gt_line_counts,
        "players": players_gt,
    }


def save_ground_truth_json(records: List[Dict[str, Any]], output_path: Path) -> Path:
    """Lưu danh sách ground-truth ra file JSON để đối chiếu trong đánh giá."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    return output_path