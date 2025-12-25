import cv2
import pandas as pd
import numpy as np
from ultralytics import YOLO
import cvzone
from multiprocessing import shared_memory
import subprocess
import time

# Load YOLO model (using Edge TPU optimized TFLite model)
model = YOLO('240_yolov8n_full_integer_quant_edgetpu.tflite')

# Read class names from file
with open("yolo8n_coco.txt", "r") as my_file:
    class_list = my_file.read().split("\n")

# Shared memory setup
frame_shape = (240, 240, 3)  # Adjust based on your resolution
frame_size = np.prod(frame_shape) * np.dtype(np.uint8).itemsize

# Wait for shared memory to be available
while True:
    try:
        shm = shared_memory.SharedMemory(name="video_frame")
        print("Connected to shared memory.")
        break
    except FileNotFoundError:
        print("Waiting for shared memory to be created...")
        time.sleep(1)

frame_count = 0

# Initialize a dictionary to store previous detections for smoothing
previous_detections = {}

try:
    while True:
        # Read frame from shared memory
        frame = np.frombuffer(shm.buf[:frame_size], dtype=np.uint8).reshape(frame_shape)

        frame_count += 1
        if frame_count % 3 != 0:
            continue  # Skip frames to optimize processing speed

        # Run inference
        results = model.predict(frame, imgsz=240)
        detections = results[0].boxes.data
        detections_df = pd.DataFrame(detections).astype("float")

        current_detections = {}

        for index, row in detections_df.iterrows():
            confidence = row[4] * 100  # Confidence as percentage

            if confidence > 50:  # Filter detections with confidence > 50%
                x1, y1, x2, y2 = int(row[0]), int(row[1]), int(row[2]), int(row[3])
                class_id = int(row[5])
                class_name = class_list[class_id]

                # Store current detections to reduce flickering
                current_detections[class_id] = (x1, y1, x2, y2, confidence)

                # Draw detection box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cvzone.putTextRect(frame, f'{class_name} {int(confidence)}%', (x1, y1), 1, 1)

        # Flicker reduction: Display previous detections if current ones are missing
        for class_id, (x1, y1, x2, y2, confidence) in previous_detections.items():
            if class_id not in current_detections:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                class_name = class_list[class_id]
                cvzone.putTextRect(frame, f'{class_name} {int(confidence)}%', (x1, y1), 1, 1)

        # Update previous detections
        previous_detections = current_detections

        cv2.imshow("YOLO Detection", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

except KeyboardInterrupt:
    pass

cv2.destroyAllWindows()
shm.close()
