from dataclasses import dataclass, asdict
from typing import List, Dict, Any
import numpy as np


@dataclass
class DetectedNode:
    node_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    xc: float
    yc: float
    conf: float
    line: str = "UNKNOWN"
    role: str = "UNKNOWN"


def _group_by_y(nodes: List[DetectedNode], y_gap_threshold: float = 0.08) -> List[List[DetectedNode]]:
    """
    Gom các node (đã chuẩn hóa yc trong [0, 1]) thành từng tuyến theo trục dọc.
    y_gap_threshold: ngưỡng chênh lệch yc giữa 2 node liên tiếp để tách sang tuyến mới.
    """
    if not nodes:
        return []

    sorted_nodes = sorted(nodes, key=lambda n: n.yc)
    lines: List[List[DetectedNode]] = [[sorted_nodes[0]]]

    for node in sorted_nodes[1:]:
        current_line = lines[-1]
        line_mean_yc = float(np.mean([n.yc for n in current_line]))
        if abs(node.yc - line_mean_yc) <= y_gap_threshold:
            current_line.append(node)
        else:
            lines.append([node])

    # Sắp xếp từng tuyến từ trái sang phải theo xc
    for line in lines:
        line.sort(key=lambda n: n.xc)

    return lines


def _assign_roles_for_line(line_nodes: List[DetectedNode], line_name: str) -> None:
    """Gán nhãn vai trò tương đối theo vị trí ngang (xc) trong từng tuyến."""
    count = len(line_nodes)
    if line_name == "GK":
        for n in line_nodes:
            n.line = "GK"
            n.role = "GK"
        return

    for idx, n in enumerate(line_nodes):
        n.line = line_name
        if line_name == "DEF":
            if count >= 4 and idx == 0:
                n.role = "LB"
            elif count >= 4 and idx == count - 1:
                n.role = "RB"
            else:
                n.role = "CB"
        elif line_name == "MID":
            if count >= 4 and idx == 0:
                n.role = "LM"
            elif count >= 4 and idx == count - 1:
                n.role = "RM"
            else:
                n.role = "CM"
        elif line_name == "FWD":
            if count >= 3 and idx == 0:
                n.role = "LW"
            elif count >= 3 and idx == count - 1:
                n.role = "RW"
            else:
                n.role = "ST"
        else:
            n.role = line_name


def recognize_formation_from_boxes(
    boxes_xyxy: np.ndarray,
    confidences: np.ndarray,
    img_width: int,
    img_height: int,
    gk_at_bottom: bool = True,
    y_gap_threshold: float = 0.08,
) -> Dict[str, Any]:
    """
    Nhận diện tuyến, vai trò và sơ đồ chiến thuật từ bounding boxes của YOLO.
    gk_at_bottom=True: thủ môn nằm ở phần dưới sân (yc lớn nhất).
    """
    nodes: List[DetectedNode] = []
    for idx, (box, conf) in enumerate(zip(boxes_xyxy, confidences)):
        x1, y1, x2, y2 = map(float, box)
        xc = ((x1 + x2) / 2.0) / max(img_width, 1)
        yc = ((y1 + y2) / 2.0) / max(img_height, 1)
        nodes.append(
            DetectedNode(
                node_id=idx,
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                xc=round(xc, 4),
                yc=round(yc, 4),
                conf=round(float(conf), 4),
            )
        )

    if not nodes:
        return {
            "total_detected": 0,
            "expected_nodes": 11,
            "is_complete_xi": False,
            "formation": "UNKNOWN",
            "line_counts": [],
            "nodes": [],
        }

    # Tách thủ môn (nếu có ít nhất 1 node ở cực biên)
    ordered_by_y = sorted(nodes, key=lambda n: n.yc, reverse=gk_at_bottom)
    gk_node = ordered_by_y[0]
    outfield_nodes = ordered_by_y[1:]

    # Chuẩn hóa chiều hướng từ hàng thủ (đầu danh sách) -> hàng công (cuối danh sách)
    if gk_at_bottom:
        # Thủ môn ở dưới (yc lớn), hàng thủ gần thủ môn hơn -> yc giảm dần
        for n in outfield_nodes:
            n.yc = 1.0 - n.yc

    grouped_lines = _group_by_y(outfield_nodes, y_gap_threshold=y_gap_threshold)
    line_counts = [len(line) for line in grouped_lines]
    formation_str = "-".join(str(c) for c in line_counts) if line_counts else "UNKNOWN"

    # Gán tên tuyến từ dưới lên trên: DEF -> MID (các tuyến giữa) -> FWD
    _assign_roles_for_line([gk_node], "GK")
    num_lines = len(grouped_lines)
    for i, line in enumerate(grouped_lines):
        if i == 0:
            line_label = "DEF"
        elif i == num_lines - 1 and num_lines >= 2:
            line_label = "FWD"
        else:
            line_label = "MID"
        _assign_roles_for_line(line, line_label)

    # Khôi phục yc gốc để trả về kết quả trực quan
    if gk_at_bottom:
        for n in outfield_nodes:
            n.yc = round(1.0 - n.yc, 4)

    all_nodes = sorted([gk_node] + outfield_nodes, key=lambda n: n.node_id)

    return {
        "total_detected": len(all_nodes),
        "expected_nodes": 11,
        "is_complete_xi": len(all_nodes) == 11,
        "formation": formation_str,
        "line_counts": line_counts,
        "nodes": [asdict(n) for n in all_nodes],
    }