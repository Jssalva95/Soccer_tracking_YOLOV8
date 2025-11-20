# src/tracking.py

import cv2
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

    def track(self, tracker_yaml: str):
        """
        Executa o rastreamento de objetos no vídeo e salva em um novo arquivo.
        """
        results = self.detector.track(self.video_path, tracker_yaml, self.output_path)

        for res in results:
            frame = res.orig_img
            if self.writer is None:
                h, w = frame.shape[:2]
                fps = 25  # Assumir 25 FPS para o vídeo
                self.writer = save_video(frame, self.output_path, writer=self.writer, fps=fps, resolution=(w, h))
            
            boxes = res.boxes
            if boxes is not None and boxes.id is not None:
                ids = boxes.id.int().cpu().numpy()
                xyxy = boxes.xyxy.int().cpu().numpy()
                for box, pid in zip(xyxy, ids):
                    cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (255, 0, 255), 2)
                    cv2.putText(frame, f"ID {pid}", (box[0], max(0, box[1] - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)

            self.writer = save_video(frame, self.output_path, writer=self.writer)
            if not show_frame(frame):
                break

        print("[INFO] Tracking finalizado.")
