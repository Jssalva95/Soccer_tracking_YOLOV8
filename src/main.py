# src/main.py

import os
from src.detector import Detector
from src.tracking import ObjectTracking
from src.video_utils import create_output_dir
from src.tracking_plotter import TrackingPlotter



def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    weights_path = os.path.join(base_dir, "yolov8s.pt")
    video_path = "/home/prometheus/soccer_tracking/data/input/1_720p_clip03.mkv"
    output_dir = os.path.join(base_dir, "../outputs")
    
    # Cria o diretório de saída
    create_output_dir(output_dir)

    # Cria o detector e rastreador
    detector = Detector(weights_path)
    tracker = ObjectTracking(detector, output_dir, video_path)

    # Inicia o rastreamento
    caminho_yaml = {
        "bytetrack":"/home/prometheus/soccer_tracking/venv/lib/python3.12/site-packages/ultralytics/cfg/trackers/bytetrack.yaml",
        "botsort":"/home/prometheus/soccer_tracking/venv/lib/python3.12/site-packages/ultralytics/cfg/trackers/botsort.yaml"
    }
    tracker.track(tracker_yaml=caminho_yaml["bytetrack"])

    # Inicialize o plotter para rastrear e plotar
    plotter = TrackingPlotter(video_path)

    # Realize o rastreamento e plotagem de trajetórias
    plotter.track_objects()

if __name__ == "__main__":
    main()
