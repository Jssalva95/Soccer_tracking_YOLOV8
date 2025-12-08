#!/usr/bin/env python
import csv
import argparse
from dataclasses import dataclass
from pathlib import Path
from collections import defaultdict

import numpy as np


@dataclass
class Box:
    frame: int
    track_id: int
    x: float
    y: float
    w: float
    h: float
    conf: float = 1.0  # GT pode usar 1.0


def load_boxes(path: str, is_gt: bool = False):
    """
    Lê um CSV no formato:
      GT:   frame,id,x,y,w,h
      Pred: frame,id,x,y,w,h,conf

    Retorna: dict[frame] -> list[Box]
    """
    boxes_by_frame = defaultdict(list)
    path = Path(path)

    with path.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            frame = int(row["frame"])
            track_id = int(row["id"])
            x = float(row["x"])
            y = float(row["y"])
            w = float(row["w"])
            h = float(row["h"])
            conf = 1.0 if is_gt else float(row.get("conf", 1.0))

            boxes_by_frame[frame].append(
                Box(frame, track_id, x, y, w, h, conf)
            )

    return boxes_by_frame


def xywh_to_xyxy(box: Box):
    """Converte (x, y, w, h) -> (x1, y1, x2, y2)."""
    x1 = box.x
    y1 = box.y
    x2 = box.x + box.w
    y2 = box.y + box.h
    return x1, y1, x2, y2


def iou(box_a: Box, box_b: Box) -> float:
    """Calcula IoU entre duas caixas."""
    ax1, ay1, ax2, ay2 = xywh_to_xyxy(box_a)
    bx1, by1, bx2, by2 = xywh_to_xyxy(box_b)

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)

    union = area_a + area_b - inter_area
    if union <= 0:
        return 0.0
    return inter_area / union


def match_frame(gt_boxes, pred_boxes, iou_thresh=0.5):
    """
    Matching simples por frame usando greedy em cima do IoU.
    Retorna listas:
      matches: [(gt_box, pred_box), ...]
      unmatched_gt: [gt_box, ...]
      unmatched_pred: [pred_box, ...]
    """
    matches = []
    unmatched_gt = gt_boxes.copy()
    unmatched_pred = pred_boxes.copy()

    if not gt_boxes or not pred_boxes:
        return [], unmatched_gt, unmatched_pred

    # Matriz de IoU
    iou_matrix = np.zeros((len(gt_boxes), len(pred_boxes)), dtype=float)
    for i, g in enumerate(gt_boxes):
        for j, p in enumerate(pred_boxes):
            iou_matrix[i, j] = iou(g, p)

    # Greedy: pegar sempre o maior IoU disponível acima do threshold
    used_gt = set()
    used_pred = set()
    while True:
        max_iou = iou_matrix.max()
        if max_iou < iou_thresh:
            break

        idx = np.unravel_index(iou_matrix.argmax(), iou_matrix.shape)
        gi, pj = idx
        if gi in used_gt or pj in used_pred:
            iou_matrix[gi, pj] = -1  # já usado, ignora
            continue

        g = gt_boxes[gi]
        p = pred_boxes[pj]
        matches.append((g, p))
        used_gt.add(gi)
        used_pred.add(pj)
        iou_matrix[gi, :] = -1
        iou_matrix[:, pj] = -1

    unmatched_gt = [g for i, g in enumerate(gt_boxes) if i not in used_gt]
    unmatched_pred = [p for j, p in enumerate(pred_boxes) if j not in used_pred]

    return matches, unmatched_gt, unmatched_pred


def evaluate(gt_path: str, pred_path: str, iou_thresh: float = 0.5):
    gt = load_boxes(gt_path, is_gt=True)
    pred = load_boxes(pred_path, is_gt=False)

    all_frames = sorted(set(gt.keys()) | set(pred.keys()))

    # Detecção
    TP = 0
    FP = 0
    FN = 0

    # Tracking (simples)
    # mapeia gt_id -> pred_id atual
    id_map = {}
    id_switches = 0
    id_true_assoc = 0   # quantas associações GT existem (para IDR)
    id_pred_assoc = 0   # quantas associações Pred existem (para IDP)
    id_tp = 0           # "corretas" (mesmo ID ao longo do tempo)

    for frame in all_frames:
        gt_boxes = gt.get(frame, [])
        pred_boxes = pred.get(frame, [])

        matches, unmatched_gt, unmatched_pred = match_frame(
            gt_boxes, pred_boxes, iou_thresh=iou_thresh
        )

        # Detecção
        TP += len(matches)
        FN += len(unmatched_gt)
        FP += len(unmatched_pred)

        # Tracking (identidade)
        id_true_assoc += len(matches)
        id_pred_assoc += len(matches)

        for g, p in matches:
            gid = g.track_id
            pid = p.track_id

            if gid not in id_map:
                # primeira vez que vemos esse GT id, associa direto
                id_map[gid] = pid
                id_tp += 1
            else:
                if id_map[gid] == pid:
                    # manteve a mesma identidade
                    id_tp += 1
                else:
                    # houve ID switch
                    id_switches += 1
                    id_map[gid] = pid  # atualiza para o novo

    # Métricas de detecção
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    # Métricas de identidade (IDF1 simplificado)
    idp = id_tp / id_pred_assoc if id_pred_assoc > 0 else 0.0
    idr = id_tp / id_true_assoc if id_true_assoc > 0 else 0.0
    idf1 = (
        2 * idp * idr / (idp + idr)
        if (idp + idr) > 0
        else 0.0
    )

    metrics = {
        "TP": TP,
        "FP": FP,
        "FN": FN,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "id_switches": id_switches,
        "id_precision": idp,
        "id_recall": idr,
        "id_f1": idf1,
    }
    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Avaliação simples de detecção + tracking (IDF1 approx) para futebol."
    )
    parser.add_argument("--gt", required=True, help="Caminho para gt.csv")
    parser.add_argument("--pred", required=True, help="Caminho para pred.csv")
    parser.add_argument(
        "--iou_thresh",
        type=float,
        default=0.5,
        help="Threshold de IoU para considerar match (default: 0.5)",
    )
    args = parser.parse_args()

    metrics = evaluate(args.gt, args.pred, iou_thresh=args.iou_thresh)

    print("=== Métricas de Detecção ===")
    print(f"TP: {metrics['TP']}")
    print(f"FP: {metrics['FP']}")
    print(f"FN: {metrics['FN']}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-score:  {metrics['f1']:.4f}")
    print()
    print("=== Métricas de Tracking (Identidade) ===")
    print(f"ID switches:   {metrics['id_switches']}")
    print(f"ID Precision:  {metrics['id_precision']:.4f}")
    print(f"ID Recall:     {metrics['id_recall']:.4f}")
    print(f"IDF1 (approx): {metrics['id_f1']:.4f}")


if __name__ == "__main__":
    main()
