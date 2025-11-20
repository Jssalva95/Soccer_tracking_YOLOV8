from collections import defaultdict
import cv2
import numpy as np
from ultralytics import YOLO


class TrackingPlotter:
    def __init__(self, video_path, model_weights="yolov8n.pt", max_tracks=30):
        """
        Inicializa o rastreamento e a plotagem de rastros dos jogadores.

        :param video_path: Caminho para o vídeo de entrada.
        :param model_weights: Caminho para o modelo YOLO (default: 'yolov8n.pt').
        :param max_tracks: Número máximo de frames a serem rastreados para cada jogador (default: 30).
        """
        self.model = YOLO(model_weights)  # Carrega o modelo YOLO
        self.video_path = video_path
        self.max_tracks = max_tracks

        # Histórico de rastreamento dos jogadores (ID: [(x, y), ...])
        self.track_history = defaultdict(lambda: [])

        # Abrindo o vídeo
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise ValueError("Não foi possível abrir o vídeo.")

    def plot_tracks(self, frame, track_id, box):
        """
        Plota a trajetória de um jogador no frame.

        :param frame: O frame atual.
        :param track_id: O ID do jogador.
        :param box: A caixa delimitadora do jogador (x, y, w, h).
        """
        x, y, w, h = box
        track = self.track_history[track_id]
        track.append((float(x), float(y)))  # Adiciona o centro da caixa (x, y)

        if len(track) > self.max_tracks:  # Mantém apenas os últimos 'max_tracks' frames
            track.pop(0)

        # Desenha a linha da trajetória
        points = np.hstack(track).astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(frame, [points], isClosed=False, color=(230, 230, 230), thickness=10)

    def track_objects(self):
        """
        Realiza o rastreamento de objetos e desenha as trajetórias no vídeo.
        """
        while True:
            ret, frame = self.cap.read()

            if not ret:
                break  # Fim do vídeo

            # Rodar o YOLOv8 no frame
            results = self.model.track(source=frame, persist=True)[0]

            # Se a detecção do YOLO for válida
            if results.boxes and results.boxes.is_track:
                boxes = results.boxes.xywh.cpu()
                track_ids = results.boxes.id.int().cpu().tolist()

                # Visualiza as caixas e rastros dos jogadores
                for box, track_id in zip(boxes, track_ids):
                    self.plot_tracks(frame, track_id, box)

            # Exibe o frame com as trajetórias
            cv2.imshow("Tracking with Trajectories", frame)

            # Se pressionar 'q', sai do loop
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        # Libera a captura de vídeo e fecha as janelas
        self.cap.release()
        cv2.destroyAllWindows()


#if __name__ == "__main__":
#    video_path = '/home/prometheus/soccer_tracking/data/input/1_720p_clip03.mkv'  # Caminho do seu vídeo
#    plotter = TrackingPlotter(video_path)
#    plotter.track_objects()
