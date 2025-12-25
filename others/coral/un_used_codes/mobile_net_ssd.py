import cv2
import pandas as pd
import numpy as np
from multiprocessing import shared_memory
from tflite_runtime.interpreter import Interpreter
from tflite_runtime.interpreter import load_delegate
import cvzone
import time

# Load Edge TPU optimized TFLite model
interpreter = Interpreter(
    model_path='ssd_mobilenet_v1_coco_quant_postprocess_edgetpu.tflite',
    experimental_delegates=[load_delegate('libedgetpu.so.1')]
)
interpreter.allocate_tensors()

# Get model details
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
height, width = input_details[0]['shape'][1:3]

# Read class names from file
with open("mobile_net_coco.txt", "r") as my_file:
    class_list = my_file.read().split("\n")

# Shared memory setup
frame_shape = (240, 240, 3)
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
previous_detections = {}

def iou(box1, box2):
    """Calculate Intersection over Union (IoU) of two bounding boxes."""
    x1, y1, x2, y2 = box1
    x1_p, y1_p, x2_p, y2_p = box2

    xi1 = max(x1, x1_p)
    yi1 = max(y1, y1_p)
    xi2 = min(x2, x2_p)
    yi2 = min(y2, y2_p)

    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    box1_area = (x2 - x1) * (y2 - y1)
    box2_area = (x2_p - x1_p) * (y2_p - y1_p)
    union_area = box1_area + box2_area - inter_area

    return inter_area / union_area if union_area != 0 else 0

try:
    while True:
        # Read frame from shared memory
        frame = np.frombuffer(shm.buf[:frame_size], dtype=np.uint8).reshape(frame_shape)

        frame_count += 1
        if frame_count % 3 != 0:
            continue  # Skip frames to optimize processing speed

        # Preprocess frame
        input_frame = cv2.resize(frame, (width, height))
        input_frame = cv2.cvtColor(input_frame, cv2.COLOR_BGR2RGB)
        input_frame = np.expand_dims(input_frame, axis=0)

        # Run inference
        interpreter.set_tensor(input_details[0]['index'], input_frame)
        interpreter.invoke()

        # Extract detection results
        boxes = interpreter.get_tensor(output_details[0]['index'])[0]  # Bounding box coordinates
        classes = interpreter.get_tensor(output_details[1]['index'])[0]  # Class index
        scores = interpreter.get_tensor(output_details[2]['index'])[0]  # Confidence scores

        current_detections = {}

        for i in range(len(scores)):
            if scores[i] > 0.6:  # Confidence threshold
                ymin, xmin, ymax, xmax = boxes[i]
                (x1, y1, x2, y2) = (
                    int(xmin * frame.shape[1]), int(ymin * frame.shape[0]),
                    int(xmax * frame.shape[1]), int(ymax * frame.shape[0])
                )
                
                # Filter out distant objects based on bounding box size
                box_area = (x2 - x1) * (y2 - y1)
                if box_area < 7000:  # Adjust this threshold as needed
                    continue  # Skip small (distant) objects
                
                class_id = int(classes[i])
                confidence = int(scores[i] * 100)

                # Smoothing detections to reduce flickering
                if class_id in previous_detections:
                    prev_x1, prev_y1, prev_x2, prev_y2, _ = previous_detections[class_id]
                    if iou((x1, y1, x2, y2), (prev_x1, prev_y1, prev_x2, prev_y2)) > 0.3:
                        x1 = int(0.8 * prev_x1 + 0.1 * x1)
                        y1 = int(0.8 * prev_y1 + 0.1 * y1)
                        x2 = int(0.8 * prev_x2 + 0.1 * x2)
                        y2 = int(0.8 * prev_y2 + 0.1 * y2)

                class_name = class_list[class_id]
                current_detections[class_id] = (x1, y1, x2, y2, confidence)

                # Draw detection box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cvzone.putTextRect(frame, f'{class_name} {confidence}%', (x1, y1), 1, 1)


        # Flicker reduction: Display previous detections if current ones are missing
        for class_id, (x1, y1, x2, y2, confidence) in previous_detections.items():
            if class_id not in current_detections:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                class_name = class_list[class_id]
                cvzone.putTextRect(frame, f'{class_name} {confidence}%', (x1, y1), 1, 1)

        previous_detections = current_detections

        cv2.imshow("MobileNet SSD Detection", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

except KeyboardInterrupt:
    pass

cv2.destroyAllWindows()
shm.close()
