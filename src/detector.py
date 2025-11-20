# src/detector.py

from ultralytics import YOLO
import torch

class Detector:
    def __init__(self, model_weights: str, device="cuda" if torch.cuda.is_available() else "cpu"):
        """
        Inicializa o detector YOLO com o peso do modelo.
        """
        self.model = YOLO(model_weights)
        self.device = device
        self.model.to(self.device)
        print(f"[INFO] Modelo carregado no dispositivo: {self.device}")

    def detect(self, video_path: str):
        """
        Realiza a detecção de objetos no vídeo.
        """
        results = self.model.predict(source=video_path, show=True, stream=False, device=self.device)
        return results

    def track(self, video_path: str, tracker_yaml: str, output_path: str, stream=True):
        """
        Realiza o tracking com o YOLO e o tracker (ByteTrack, BotSort, etc.).
        """
        results = self.model.track(
            source=video_path,
            tracker=tracker_yaml,
            persist=True,
            stream=stream,
            device=self.device
        )
        return results
