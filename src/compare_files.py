from src.detector import Detector
from src.tracking import ObjectTracking

def main():
    video_path = "/home/prometheus/soccer_tracking/data/input/1_720p_clip03.mkv"
    output_dir = "/home/prometheus/soccer_tracking/outputs"

    detector = Detector(model_weights="yolov8n.pt")
    tracker = ObjectTracking(detector, output_dir, video_path)

    tracker_yaml = "/caminho/para/bytetrack.yaml"
    tracker.track(tracker_yaml)

if __name__ == "__main__":
    main()



