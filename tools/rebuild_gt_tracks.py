#!/usr/bin/env python
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict
import math


@dataclass
class Box:
    frame: int
    x: float
    y: float
    w: float
    h: float


@dataclass
class Track:
    track_id: int
    last_box: Box
    age: int  # frames sem match


def yolo_to_xywh_pixels(cls, cx, cy, w, h, img_w, img_h):
    """
    Converte YOLO normalizado (0-1) para bbox em pixels (x, y, w, h),
    onde x, y = canto superior esquerdo.
    """
    cx *= img_w
    cy *= img_h
    w *= img_w
    h *= img_h
    x = cx - w / 2
    y = cy - h / 2
    return x, y, w, h


def iou(box_a: Box, box_b: Box) -> float:
    """
    Calcula IoU entre duas caixas (x, y, w, h) em pixels.
    """
    ax1, ay1 = box_a.x, box_a.y
    ax2, ay2 = box_a.x + box_a.w, box_a.y + box_a.h

    bx1, by1 = box_b.x, box_b.y
    bx2, by2 = box_b.x + box_b.w, box_b.y + box_b.h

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


def read_yolo_frame_file(txt_path: Path, frame_number: int, img_w: int, img_h: int) -> List[Box]:
    """
    Lê um arquivo YOLO (.txt) de um frame e devolve uma lista de Box em pixels.
    Formato do arquivo:
        class cx cy w h
    com valores normalizados.
    """
    boxes = []
    if not txt_path.exists():
        return boxes

    with txt_path.open() as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls, cx, cy, w, h = map(float, parts[:5])
            x, y, ww, hh = yolo_to_xywh_pixels(cls, cx, cy, w, h, img_w, img_h)
            boxes.append(Box(frame=frame_number, x=x, y=y, w=ww, h=hh))

    return boxes


def rebuild_tracks(ann_dir: str,
                   output_csv: str,
                   img_w: int,
                   img_h: int,
                   iou_thresh: float = 0.5,
                   max_age: int = 10):
    """
    Reconstrói IDs automaticamente a partir de anotações YOLO por frame.

    - ann_dir: diretório com arquivos frame_000001.txt, frame_000002.txt, ...
    - output_csv: caminho do gt_tracks.csv gerado
    - img_w, img_h: dimensões do vídeo em pixels
    - iou_thresh: IoU mínimo para associar um box com um track
    - max_age: nº máx de frames que um track pode ficar sem match antes de ser encerrado
    """
    ann_dir = Path(ann_dir)
    txt_files = sorted(ann_dir.glob("frame_*.txt"))
    if not txt_files:
        print(f"[ERRO] Nenhum frame_*.txt encontrado em {ann_dir}")
        return

    # Tracks ativos
    active_tracks: List[Track] = []
    next_track_id = 0

    # Abrir CSV de saída
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "id", "x", "y", "w", "h"])

        # Iterar pelos frames em ordem
        for txt_file in txt_files:
            frame_str = txt_file.stem.split("_")[1]
            frame_number = int(frame_str)

            # Lê as boxes GT desse frame
            frame_boxes: List[Box] = read_yolo_frame_file(txt_file, frame_number, img_w, img_h)

            # Marca todos os tracks inicialmente como "não associados"
            unmatched_tracks = set(range(len(active_tracks)))
            unmatched_boxes = set(range(len(frame_boxes)))

            # Calcula IoU entre cada track ativo e cada box novo
            # e faz matching greedy
            matches = []
            iou_pairs = []
            for ti, track in enumerate(active_tracks):
                for bi, box in enumerate(frame_boxes):
                    iou_val = iou(track.last_box, box)
                    if iou_val >= iou_thresh:
                        iou_pairs.append((iou_val, ti, bi))

            # Ordena por IoU decrescente
            iou_pairs.sort(reverse=True, key=lambda x: x[0])

            used_tracks = set()
            used_boxes = set()
            for iou_val, ti, bi in iou_pairs:
                if ti in used_tracks or bi in used_boxes:
                    continue
                used_tracks.add(ti)
                used_boxes.add(bi)
                unmatched_tracks.discard(ti)
                unmatched_boxes.discard(bi)
                matches.append((ti, bi))

            # Atualiza tracks casados
            for ti, bi in matches:
                track = active_tracks[ti]
                box = frame_boxes[bi]
                track.last_box = box
                track.age = 0

                # escreve linha no CSV
                writer.writerow([
                    box.frame,
                    track.track_id,
                    int(round(box.x)),
                    int(round(box.y)),
                    int(round(box.w)),
                    int(round(box.h))
                ])

            # Tracks não casados: aumentam idade
            # e se passar do max_age, removemos
            new_active_tracks = []
            for idx, track in enumerate(active_tracks):
                if idx in unmatched_tracks:
                    track.age += 1
                    if track.age <= max_age:
                        new_active_tracks.append(track)
                    # se > max_age, track é encerrado
                else:
                    new_active_tracks.append(track)
            active_tracks = new_active_tracks

            # Boxes não casados: viram novos tracks
            for bi in unmatched_boxes:
                box = frame_boxes[bi]
                t = Track(
                    track_id=next_track_id,
                    last_box=box,
                    age=0
                )
                next_track_id += 1
                active_tracks.append(t)

                # Escreve esse novo track no CSV
                writer.writerow([
                    box.frame,
                    t.track_id,
                    int(round(box.x)),
                    int(round(box.y)),
                    int(round(box.w)),
                    int(round(box.h))
                ])

    print(f"[OK] Pseudo-GT com IDs reconstruídos salvo em: {out_path}")


if __name__ == "__main__":
    # Exemplo de uso:
    rebuild_tracks(
        ann_dir="/home/prometheus/soccer_tracking/data/annotations",  # pasta dos frame_000xxx.txt
        output_csv="/home/prometheus/soccer_tracking/src/gt_tracks.csv",
        img_w=1280,   # CONFIRME a resolução do vídeo
        img_h=720,    # CONFIRME a resolução do vídeo
        iou_thresh=0.5,
        max_age=10
    )
