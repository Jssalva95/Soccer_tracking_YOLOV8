# src/tracking.py

import cv2
import csv
from pathlib import Path

from src.video_utils import save_video, show_frame


class ObjectTracking:
    def __init__(self, detector, output_dir: str, video_path: str):
        """
        Inicializa o rastreador com o detector (YOLO) e configura diretório de saída.
        """
        self.detector = detector
        self.output_dir = output_dir
        self.video_path = video_path
        self.video_stem = video_path.split("/")[-1].split(".")[0]
        self.output_path = f"{output_dir}/{self.video_stem}_tracked.mp4"
        self.writer = None

        # caminho do arquivo de predições
        self.pred_csv_path = Path(output_dir) / f"{self.video_stem}_pred.csv"

    def track(self, tracker_yaml: str):
        """
        Executa o rastreamento de objetos no vídeo, salva o vídeo anotado
        e gera um arquivo CSV com as predições no formato:

        frame,id,x,y,w,h,conf
        """
        # results: generator/iterable vindo do detector (YOLO.track)
        results = self.detector.track(self.video_path, tracker_yaml, self.output_path)

        frame_idx = 0

        # abre o CSV UMA VEZ só aqui
        with self.pred_csv_path.open("w", newline="") as f_csv:
            csv_writer = csv.writer(f_csv)
            csv_writer.writerow(["frame", "id", "x", "y", "w", "h", "conf"])

            for res in results:
                frame_idx += 1
                frame = res.orig_img

                # cria o writer de vídeo na primeira iteração
                if self.writer is None:
                    h, w = frame.shape[:2]
                    fps = getattr(res, "fps", 25) or 25
                    self.writer = save_video(
                        frame,
                        self.output_path,
                        writer=self.writer,
                        fps=fps,
                        resolution=(w, h),
                    )

                boxes = res.boxes

                if boxes is not None and len(boxes) > 0 and boxes.id is not None:
                    # xyxy: [N, 4] -> x1, y1, x2, y2
                    xyxy = boxes.xyxy.cpu().numpy()
                    ids = boxes.id.int().cpu().numpy()
                    confs = boxes.conf.cpu().numpy()

                    for (x1, y1, x2, y2), pid, conf in zip(xyxy, ids, confs):
                        x1, y1, x2, y2 = float(x1), float(y1), float(x2), float(y2)
                        w_box = x2 - x1
                        h_box = y2 - y1

                        # desenha retângulo e ID no frame
                        cv2.rectangle(
                            frame,
                            (int(x1), int(y1)),
                            (int(x2), int(y2)),
                            (255, 0, 255),
                            2,
                        )
                        cv2.putText(
                            frame,
                            f"ID {int(pid)}",
                            (int(x1), max(0, int(y1) - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (255, 0, 255),
                            2,
                        )

                        # registra no CSV no formato (x, y, w, h)
                        csv_writer.writerow(
                            [
                                frame_idx,
                                int(pid),
                                x1,
                                y1,
                                w_box,
                                h_box,
                                float(conf),
                            ]
                        )

                # grava frame anotado no vídeo de saída
                self.writer = save_video(
                    frame, self.output_path, writer=self.writer
                )

                # mostra frame
                if not show_frame(frame):
                    break

        print("[INFO] Tracking finalizado.")
        print(f"[INFO] Predições salvas em: {self.pred_csv_path}")
