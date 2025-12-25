import pyrealsense2 as rs
import cv2
import numpy as np
import time
import threading
import queue
from pycoral.adapters.common import input_size
from pycoral.adapters.detect import get_objects
from pycoral.utils.edgetpu import make_interpreter, run_inference

# Configuration - Updated for EfficientDet Lite2
MODEL_PATH = 'efficientdet_lite2_448_ptq_edgetpu.tflite'

# Intel RealSense Configuration
DEPTH_WIDTH = 640
DEPTH_HEIGHT = 480
COLOR_WIDTH = 640
COLOR_HEIGHT = 480
FPS = 30
# Updated input size for EfficientDet Lite2
PROCESS_WIDTH = 448
PROCESS_HEIGHT = 448

TARGET_OBJECT = 'chair'
THRESHOLD = 0.5
TOP_K = 10

# Global variables for threading
frame_queue = queue.Queue(maxsize=2)  # Small queue to avoid memory buildup
detection_results = {}
detection_lock = threading.Lock()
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
    """Background thread for object detection using TPU"""
    global stop_threads, detection_results
    
    # Initialize TPU interpreter in this thread
    interpreter = make_interpreter(MODEL_PATH)
    interpreter.allocate_tensors()
    inference_size = input_size(interpreter)
    
    print(f"Detection thread started - Model input size: {inference_size}")
    
    detection_fps_count = 0
    detection_fps_start = time.time()
    
    while not stop_threads:
        try:
            # Get frame from queue (non-blocking)
            frame_data = frame_queue.get(timeout=0.1)
            if frame_data is None:
                continue
                
            color_resized, frame_id, timestamp = frame_data
            
            # Prepare for TPU inference - EfficientDet expects RGB
            rgb_resized = cv2.cvtColor(color_resized, cv2.COLOR_BGR2RGB)
            
            # Ensure the image is uint8
            if rgb_resized.dtype != np.uint8:
                rgb_resized = rgb_resized.astype(np.uint8)
            
            # Run inference
            inference_start = time.time()
            run_inference(interpreter, rgb_resized.tobytes())
            objs = get_objects(interpreter, THRESHOLD)[:TOP_K]
            inference_time = time.time() - inference_start
            
            # Process detections for target object
            target_detections = []
            height, width = color_resized.shape[:2]
            scale_x = width / inference_size[0] if inference_size[0] > 0 else 1.0
            scale_y = height / inference_size[1] if inference_size[1] > 0 else 1.0
            
            for obj in objs:
                label = coco_labels.get(obj.id, f'id_{obj.id}')
                confidence = obj.score
                
                if label == TARGET_OBJECT and confidence >= THRESHOLD:
                    # Scale bounding box to frame size
                    bbox = obj.bbox.scale(scale_x, scale_y)
                    x0, y0 = int(bbox.xmin), int(bbox.ymin)
                    x1, y1 = int(bbox.xmax), int(bbox.ymax)
                    
                    # Ensure coordinates are within bounds
                    x0 = max(0, min(x0, width - 1))
                    y0 = max(0, min(y0, height - 1))
                    x1 = max(0, min(x1, width - 1))
                    y1 = max(0, min(y1, height - 1))
                    
                    target_detections.append({
                        'bbox': (x0, y0, x1, y1),
                        'confidence': confidence,
                        'label': label
                    })
                    
                    print(f"DETECTED {TARGET_OBJECT.upper()}: {confidence:.3f} at [{x0},{y0},{x1},{y1}]")
            
            # Update global detection results with thread lock
            with detection_lock:
                detection_results[frame_id] = {
                    'detections': target_detections,
                    'inference_time': inference_time,
                    'timestamp': timestamp,
                    'processed_at': time.time()
                }
            
            # Calculate detection FPS
            detection_fps_count += 1
            if detection_fps_count % 10 == 0:
                detection_fps = 10 / (time.time() - detection_fps_start)
                print(f"Detection FPS: {detection_fps:.1f}")
                detection_fps_start = time.time()
                
        except queue.Empty:
            continue
        except Exception as e:
            print(f"Detection thread error: {e}")
            continue

def draw_detections(frame, frame_id):
    """Draw detection results on frame"""
    global detection_results
    
    # Get latest detection results for this frame or most recent
    current_detections = None
    latest_inference_time = 0
    
    with detection_lock:
        if frame_id in detection_results:
            current_detections = detection_results[frame_id]
        elif detection_results:
            # Use most recent detection result
            latest_key = max(detection_results.keys())
            current_detections = detection_results[latest_key]
            
        # Clean up old detection results (keep only last 10)
        if len(detection_results) > 10:
            old_keys = sorted(detection_results.keys())[:-10]
            for key in old_keys:
                del detection_results[key]
    
    if current_detections:
        detections = current_detections['detections']
        latest_inference_time = current_detections['inference_time']
        
        # Draw all detections
        for detection in detections:
            x0, y0, x1, y1 = detection['bbox']
            confidence = detection['confidence']
            label = detection['label']
            
            # Draw bounding box
            cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 0), 2)
            
            # Draw label and confidence
            label_text = f'{label}: {confidence:.2f}'
            text_size = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            
            # Background for text
            cv2.rectangle(frame, (x0, y0 - text_size[1] - 10), 
                        (x0 + text_size[0], y0), (0, 255, 0), -1)
            
            # Text
            cv2.putText(frame, label_text, (x0, y0 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        
        return len(detections), latest_inference_time
    
    return 0, latest_inference_time

def add_text_overlay(frame, video_fps, detection_count, inference_time):
    """Add text overlay with performance info"""
    height, width = frame.shape[:2]
    
    # Video FPS (should be ~30)
    fps_text = f"Video FPS: {video_fps:.1f}"
    cv2.putText(frame, fps_text, (width - 150, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    
    # Detection inference time
    if inference_time > 0:
        inference_text = f"TPU: {inference_time*1000:.1f}ms"
        cv2.putText(frame, inference_text, (width - 150, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    # Detection count
    detection_text = f"{TARGET_OBJECT.upper()} detected: {detection_count}"
    cv2.putText(frame, detection_text, (10, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Target object info
    target_text = f"Looking for: {TARGET_OBJECT.upper()} (>{THRESHOLD:.0%})"
    cv2.putText(frame, target_text, (10, 60),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
    
    # Model info
    model_text = f"EfficientDet Lite2 (Background Thread)"
    cv2.putText(frame, model_text, (10, height - 20),
               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (128, 128, 128), 1)

def main():
    global stop_threads, frame_queue
    
    # Configure RealSense pipeline
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, COLOR_WIDTH, COLOR_HEIGHT, rs.format.bgr8, FPS)
    
    # Start streaming
    profile = pipeline.start(config)
    
    # Start detection thread
    detection_thread_handle = threading.Thread(target=detection_thread, daemon=True)
    detection_thread_handle.start()
    
    # Video FPS calculation
    frame_count = 0
    fps_start_time = time.time()
    fps_update_interval = 30
    current_video_fps = 0.0
    frame_id = 0
    
    try:
        print("Multi-threaded Object Detection - Press 'q' to quit")
        print(f"Video running at ~30 FPS, Detection running at ~6-7 FPS")
        print(f"Looking for {TARGET_OBJECT} with confidence > {THRESHOLD}")
        
        while True:
            frame_start_time = time.time()
            
            # Get frame from RealSense
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            
            if not color_frame:
                continue
            
            # Convert to numpy array and resize
            color_image = np.asanyarray(color_frame.get_data())
            color_resized = cv2.resize(color_image, (PROCESS_WIDTH, PROCESS_HEIGHT))
            
            # Send frame to detection thread (non-blocking)
            try:
                frame_queue.put((color_resized.copy(), frame_id, time.time()), block=False)
            except queue.Full:
                # Skip if queue is full to maintain video smoothness
                pass
            
            # Draw detection results from background thread
            detection_count, inference_time = draw_detections(color_resized, frame_id)
            
            # Calculate video FPS
            frame_count += 1
            if frame_count % fps_update_interval == 0:
                current_time = time.time()
                elapsed_time = current_time - fps_start_time
                current_video_fps = fps_update_interval / elapsed_time
                fps_start_time = current_time
            
            # Add text overlays
            add_text_overlay(color_resized, current_video_fps, detection_count, inference_time)
            
            # Display frame
            cv2.imshow('Multi-threaded Object Detection', color_resized)
            
            frame_id += 1
            
            # Exit on 'q'
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        # Clean shutdown
        stop_threads = True
        pipeline.stop()
        cv2.destroyAllWindows()
        
        # Wait for detection thread to finish
        detection_thread_handle.join(timeout=2.0)
        
        # Print final statistics
        if frame_count > 0:
            total_time = time.time() - fps_start_time + (frame_count % fps_update_interval) / current_video_fps if current_video_fps > 0 else 0
            avg_fps = frame_count / total_time if total_time > 0 else 0
            print(f"\nFinal Statistics:")
            print(f"Total frames processed: {frame_count}")
            print(f"Average Video FPS: {avg_fps:.1f}")

if __name__ == '__main__':
    main()
