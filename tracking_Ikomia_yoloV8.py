from ikomia.dataprocess.workflow import Workflow
from ikomia.utils.displayIO import display
import cv2
from ultralytics import YOLO


# Replace 'your_video_path.mp4' with the actual video file path
input_video_path = '/home/prometheus/soccer_tracking/data/input/1_720p_clip03.mkv'
output_video_path = '/home/prometheus/soccer_tracking/outputs/bytetrack_output_video.avi'

# Init your workflow
wf = Workflow()

# YOLOv8 - Adicionando a tarefa de detecção de objetos
# Use o modelo YOLOv8 da lib ultralytics
yolo_model = YOLO('yolov8s.pt')  # Ou o modelo yolov8n.pt

# Adicionar o algoritmo de detecção de objetos com YOLOv8
detector = wf.add_task(name="infer_yolo_v8", algorithm=yolo_model, auto_connect=True)

# Adicionar algoritmo de rastreamento ByteTrack
tracking = wf.add_task(name="infer_bytetrack", auto_connect=True)

tracking.set_parameters({
    "categories": "all",
    "conf_thres": 0.5,
})

# Open the video file
stream = cv2.VideoCapture(input_video_path)
if not stream.isOpened():
    print("Error: Could not open video.")
    exit()

# Get video properties for the output
frame_width = int(stream.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(stream.get(cv2.CAP_PROP_FRAME_HEIGHT))
frame_rate = stream.get(cv2.CAP_PROP_FPS)

# Define the codec and create VideoWriter object
fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter(output_video_path, fourcc, frame_rate, (frame_width, frame_height))

while True:
    # Read image from stream
    ret, frame = stream.read()

    # Test if the video has ended or there is an error
    if not ret:
        print("Info: End of video or error.")
        break

    # Run the workflow on current frame
    wf.run_on(array=frame)

    # Get results
    image_out = tracking.get_output(0)
    obj_detect_out = tracking.get_output(1)

    # Convert the result to BGR color space for displaying
    img_out = image_out.get_image_with_graphics(obj_detect_out)
    img_res = cv2.cvtColor(img_out, cv2.COLOR_RGB2BGR)

    # Save the resulting frame
    out.write(img_out)

    # Display
    display(img_res, title="ByteTrack", viewer="opencv")

    # Press 'q' to quit the video processing
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# After the loop release everything
stream.release()
out.release()
cv2.destroyAllWindows()
