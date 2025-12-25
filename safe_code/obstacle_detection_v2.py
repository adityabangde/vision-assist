import pyrealsense2 as rs
import cv2
import numpy as np
import time
import threading
import queue
from pycoral.adapters.common import input_size
from pycoral.adapters.detect import get_objects
from pycoral.utils.edgetpu import make_interpreter, run_inference

# Configuration
MODEL_PATH = 'efficientdet_lite2_448_ptq_edgetpu.tflite'
TARGET_OBJECT = 'chair'
THRESHOLD = 0.5
TOP_K = 10

# Camera settings
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
FPS = 30

# Global variables for threading
frame_queue = queue.Queue(maxsize=2)
detection_results = queue.Queue(maxsize=1)
stop_threads = False

# COCO labels
coco_labels = {
    0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "airplane", 5: "bus", 6: "train", 7: "truck", 8: "boat",
    9: "traffic light", 10: "fire hydrant", 12: "stop sign", 13: "parking meter", 14: "bench", 15: "bird", 16: "cat",
    17: "dog", 18: "horse", 19: "sheep", 20: "cow", 21: "elephant", 22: "bear", 23: "zebra", 24: "giraffe",
    26: "backpack", 27: "umbrella", 30: "handbag", 31: "tie", 32: "suitcase", 33: "frisbee", 34: "skis",
    35: "snowboard", 36: "sports ball", 37: "kite", 38: "baseball bat", 39: "baseball glove", 40: "skateboard",
    41: "surfboard", 42: "tennis racket", 43: "bottle", 45: "wine glass", 46: "cup", 47: "fork", 48: "knife",
    49: "spoon", 50: "bowl", 51: "banana", 52: "apple", 53: "sandwich", 54: "orange", 55: "broccoli", 56: "carrot",
    57: "hot dog", 58: "pizza", 59: "donut", 60: "cake", 61: "chair", 62: "couch", 63: "potted plant", 64: "bed",
    66: "dining table", 69: "toilet", 71: "tv", 72: "laptop", 73: "mouse", 74: "remote", 75: "keyboard",
    76: "cell phone", 77: "microwave", 78: "oven", 79: "toaster", 80: "sink", 81: "refrigerator", 83: "book",
    84: "clock", 85: "vase", 86: "scissors", 87: "teddy bear", 88: "hair drier", 89: "toothbrush"
}

def detection_thread():
    """TPU detection thread - runs at ~7-10 FPS"""
    global stop_threads
    
    # Initialize TPU
    interpreter = make_interpreter(MODEL_PATH)
    interpreter.allocate_tensors()
    inference_size = input_size(interpreter)
    
    print(f"TPU initialized - Model input size: {inference_size}")
    
    while not stop_threads:
        try:
            # Get frame from queue (blocking with timeout)
            frame = frame_queue.get(timeout=0.1)
            if frame is None:
                continue
            
            # Resize frame to model input size
            resized_frame = cv2.resize(frame, inference_size)
            rgb_frame = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
            
            # Run TPU inference
            run_inference(interpreter, rgb_frame.tobytes())
            objs = get_objects(interpreter, THRESHOLD)[:TOP_K]
            
            # Process detections
            detections = []
            for obj in objs:
                label = coco_labels.get(obj.id, f'id_{obj.id}')
                
                if label == TARGET_OBJECT:
                    # Scale bbox from model size back to camera size
                    bbox = obj.bbox
                    x0 = int(bbox.xmin * CAMERA_WIDTH / inference_size[0])
                    y0 = int(bbox.ymin * CAMERA_HEIGHT / inference_size[1])
                    x1 = int(bbox.xmax * CAMERA_WIDTH / inference_size[0])
                    y1 = int(bbox.ymax * CAMERA_HEIGHT / inference_size[1])
                    
                    # Clamp to frame bounds
                    x0 = max(0, min(x0, CAMERA_WIDTH - 1))
                    y0 = max(0, min(y0, CAMERA_HEIGHT - 1))
                    x1 = max(0, min(x1, CAMERA_WIDTH - 1))
                    y1 = max(0, min(y1, CAMERA_HEIGHT - 1))
                    
                    detections.append({
                        'bbox': (x0, y0, x1, y1),
                        'confidence': obj.score,
                        'label': label
                    })
            
            # Send results back to main thread (non-blocking)
            try:
                detection_results.put(detections, block=False)
            except queue.Full:
                # Remove old result and add new one
                try:
                    detection_results.get_nowait()
                except queue.Empty:
                    pass
                detection_results.put(detections, block=False)
                
        except queue.Empty:
            continue
        except Exception as e:
            print(f"Detection error: {e}")

def main():
    global stop_threads
    
    # Setup camera
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, CAMERA_WIDTH, CAMERA_HEIGHT, rs.format.bgr8, FPS)
    
    # Start camera
    pipeline.start(config)
    
    # Start detection thread
    detection_thread_handle = threading.Thread(target=detection_thread, daemon=True)
    detection_thread_handle.start()
    
    # Latest detection results
    current_detections = []
    
    print(f"Looking for: {TARGET_OBJECT}")
    print("Press 'q' to quit")
    
    try:
        while True:
            # Get camera frame
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            
            if not color_frame:
                continue
            
            frame = np.asanyarray(color_frame.get_data())
            
            # Send frame to detection thread (non-blocking)
            try:
                frame_queue.put(frame.copy(), block=False)
            except queue.Full:
                # Skip if queue full - keep camera smooth
                pass
            
            # Get latest detection results (non-blocking)
            try:
                current_detections = detection_results.get_nowait()
            except queue.Empty:
                # Keep using previous detections
                pass
            
            # Draw bounding boxes
            for detection in current_detections:
                x0, y0, x1, y1 = detection['bbox']
                confidence = detection['confidence']
                
                # Draw green rectangle
                cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 0), 2)
                
                # Draw confidence
                text = f"{confidence:.2f}"
                cv2.putText(frame, text, (x0, y0 - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # Show frame
            cv2.imshow('Object Detection', frame)
            
            # Exit on 'q'
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    except KeyboardInterrupt:
        pass
    finally:
        stop_threads = True
        pipeline.stop()
        cv2.destroyAllWindows()
        detection_thread_handle.join(timeout=1.0)
        print("Stopped")

if __name__ == '__main__':
    main()
