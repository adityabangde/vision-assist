import cv2
import numpy as np
import threading
import queue
import time
from multiprocessing import shared_memory
from pycoral.adapters.common import input_size
from pycoral.adapters.detect import get_objects
from pycoral.utils.dataset import read_label_file
from pycoral.utils.edgetpu import make_interpreter, run_inference

# ---------- Parameters ----------
CAMERA_RES = (240, 180)
OVERLAY_ALPHA = 0.5

# Fixed shift values
SHIFT_X = 42 - 50  # -8
SHIFT_Y = 36 - 50  # -14

# MobileNet Configuration
MODEL_PATH = 'mobilenet_ssd_v2_coco_quant_postprocess_edgetpu.tflite'
LABEL_PATH = 'coco_labels.txt'
TOP_K = 10
THRESHOLD = 0.3
MIN_MATCH_THRESHOLD = 25
EXPAND_PIXELS = 40

# ToF Processing Parameters
confidence_value = 20
max_depth_value = 900

# COCO labels with their class IDs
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

# Convert label list to lowercase label → ID map for fast lookup
label_to_id = {v.lower(): k for k, v in coco_labels.items()}

# ---------- Utility Functions ----------

def ensure_same_shape(img1, img2):
    """Ensure both images have the same size and 3 channels."""
    img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
    if img1.ndim == 2:
        img1 = cv2.cvtColor(img1, cv2.COLOR_GRAY2BGR)
    if img2.ndim == 2:
        img2 = cv2.cvtColor(img2, cv2.COLOR_GRAY2BGR)
    if img1.shape[2] != 3:
        img1 = cv2.cvtColor(img1, cv2.COLOR_GRAY2BGR)
    if img2.shape[2] != 3:
        img2 = cv2.cvtColor(img2, cv2.COLOR_GRAY2BGR)
    return img1, img2

def shift_image(image, shift_x, shift_y):
    """Shift image using affine transform."""
    M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
    shifted = cv2.warpAffine(image, M, (image.shape[1], image.shape[0]))
    return shifted

def classify_surface_by_slope(depth_data):
    """Surface classification using slope analysis"""
    h, w = depth_data.shape
    classification_mask = np.full_like(depth_data, fill_value=0, dtype=np.uint8)

    simplified_depth = (depth_data / 100).astype(np.uint8)
    window_size = 10

    for x in range(w):
        bump = False
        for y in range(h - 1, 0, -1):
            top = int(simplified_depth[y - window_size, x])
            bottom = int(simplified_depth[y, x])

            if depth_data[y - window_size, x] == 4000 or depth_data[y, x] == 4000:
                continue

            if top == 0 or bottom == 0:
                continue

            slope = (bottom - top) / float(window_size)
            
            if slope >= 0.1 and not bump:
                bump = True
            elif slope < 0 and bump:
                bump = False
                
            if bump:
                classification_mask[y, x] = 255

    return classification_mask

def getPreviewRGB(preview: np.ndarray, confidence: np.ndarray, depth: np.ndarray, max_depth=1500):
    """Process preview image with confidence and depth masks"""
    preview = np.nan_to_num(preview)
    mask = confidence < confidence_value
    
    depth_mask = depth <= max_depth
    valid_mask = np.logical_and(mask, depth_mask)
    preview[mask] = (0, 0, 0)
    
    return preview, mask, valid_mask

def detect_obstacles_and_surfaces(tof_frame, depth_data, confidence_data):
    """Detect obstacles and surfaces from ToF data using the exact method from rough.py"""
    # Apply getPreviewRGB processing
    result_image, black_mask, valid_mask = getPreviewRGB(tof_frame.copy(), confidence_data, depth_data, max_depth_value)
    
    # Set invalid depth to high value (like in rough.py)
    depth_processed = depth_data.copy().astype(np.float32)
    depth_processed[black_mask] = 4000
    
    # Surface classification using slope analysis
    classified_mask = classify_surface_by_slope(depth_processed)
    
    # Step 1: Remove small white noise using morphological opening
    open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    opened_mask = cv2.morphologyEx(classified_mask, cv2.MORPH_OPEN, open_kernel)

    # Step 2: Fill small gaps using morphological closing
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    cleaned_mask = cv2.morphologyEx(opened_mask, cv2.MORPH_CLOSE, close_kernel)

    # Find contours for object edges only
    final_mask = np.zeros_like(classified_mask)
    contours, _ = cv2.findContours(cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 40:  # Adjust area threshold if needed
            cv2.drawContours(final_mask, [cnt], -1, 255, thickness=-1)
    
    # Find final contours for obstacles
    obstacles = []
    contours, _ = cv2.findContours(final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 20:  # Minimum area threshold from rough.py
            # Use convex hull and approximation like in rough.py
            hull = cv2.convexHull(cnt)
            epsilon = 0.005 * cv2.arcLength(hull, True)
            approx = cv2.approxPolyDP(hull, epsilon, True)
            
            # Get bounding rect for obstacle
            x, y, w, h = cv2.boundingRect(approx)
            obstacles.append({
                'bbox': (x, y, w, h),
                'contour': approx,
                'hull': hull,
                'type': 'obstacle'
            })
    
    return obstacles, final_mask

class TextInputListener:
    def __init__(self, command_queue):
        self.command_queue = command_queue
        self.listening = True
    
    def listen_for_commands(self):
        """Text input loop running in separate thread"""
        print("Text input active. Type any COCO object name to start tracking.")
        print("Available objects: person, car, chair, bottle, laptop, etc.")
        print("Commands: 'stop' to quit, 'reset' to restart")
        
        while self.listening:
            try:
                command = input("Enter object name: ").lower().strip()
                
                if command in ['stop', 'quit', 'exit']:
                    self.command_queue.put('STOP')
                    break
                elif command in ['reset', 'restart', 'new']:
                    self.command_queue.put('RESET')
                elif command in label_to_id:
                    print(f"Command received: Track '{command}'")
                    self.command_queue.put(command)
                else:
                    print(f"Unknown object: {command}")
                    print("Available objects: person, car, chair, bottle, laptop, cup, etc.")
                    
            except Exception as e:
                print(f"Input error: {e}")
                break
    
    def stop(self):
        self.listening = False

class SimpleSmoothTracker:
    def __init__(self):
        # SIFT setup
        self.sift = cv2.SIFT_create(nfeatures=2000)
        
        # FLANN matcher
        FLANN_INDEX_KDTREE = 1
        index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
        search_params = dict(checks=50)
        self.flann = cv2.FlannBasedMatcher(index_params, search_params)
        
        # Tracking state
        self.tracker = None
        self.tracking_active = False
        self.tracker_id = 1
        self.min_matches = MIN_MATCH_THRESHOLD
        
        # Smoothing and position tracking
        self.current_center = None
        self.previous_center = None
        self.smoothing_factor = 0.7
        self.frame_center = None
        
        # Direction tracking for servo control
        self.direction_x = "CENTER"
        self.direction_y = "CENTER"

    def set_frame_center(self, frame_shape):
        """Set frame center for direction calculation"""
        h, w = frame_shape[:2]
        self.frame_center = (w // 2, h // 2)

    def extract_features_with_surrounding(self, bbox, frame):
        """Extract features from bbox and surrounding area"""
        x, y, w, h = bbox
        frame_h, frame_w = frame.shape[:2]
        
        # Calculate expanded region
        expand_x = max(EXPAND_PIXELS, w // 4)
        expand_y = max(EXPAND_PIXELS, h // 4)
        
        x_exp = max(0, x - expand_x)
        y_exp = max(0, y - expand_y)
        w_exp = min(frame_w - x_exp, w + 2 * expand_x)
        h_exp = min(frame_h - y_exp, h + 2 * expand_y)
        
        expanded_roi = frame[y_exp:y_exp+h_exp, x_exp:x_exp+w_exp].copy()
        
        if expanded_roi.size == 0:
            return None, None, None
            
        gray = cv2.cvtColor(expanded_roi, cv2.COLOR_BGR2GRAY)
        kp, desc = self.sift.detectAndCompute(gray, None)
        
        if desc is None or len(desc) < self.min_matches:
            return None, None, None
            
        # Adjust keypoint coordinates
        adjusted_kp = []
        for keypoint in kp:
            new_kp = cv2.KeyPoint(
                keypoint.pt[0] + x_exp,
                keypoint.pt[1] + y_exp,
                keypoint.size,
                keypoint.angle,
                keypoint.response,
                keypoint.octave,
                keypoint.class_id
            )
            adjusted_kp.append(new_kp)
        
        return adjusted_kp, desc, expanded_roi

    def initialize_tracker(self, bbox, frame, label):
        """Initialize tracker"""
        x, y, w, h = bbox
        
        # Ensure bbox is within frame bounds
        x = max(0, x)
        y = max(0, y)
        w = min(w, frame.shape[1] - x)
        h = min(h, frame.shape[0] - y)

        if w < 20 or h < 20:
            return False

        # Set frame center
        self.set_frame_center(frame.shape)

        # Extract features
        kp, desc, template_img = self.extract_features_with_surrounding((x, y, w, h), frame)
        
        if kp is None or desc is None:
            return False

        # Store tracker data
        self.tracker = {
            'id': self.tracker_id,
            'original_bbox': (x, y, w, h),
            'template_kp': kp,
            'template_desc': desc,
            'label': label
        }
        
        # Initialize position
        self.current_center = (x + w//2, y + h//2)
        self.previous_center = self.current_center
        self.tracking_active = True
        
        print(f"Tracker initialized - ID: {self.tracker_id}, Label: {label}")
        return True

    def smooth_position(self, new_center):
        """Apply smoothing to position for stable tracking"""
        if self.current_center is None:
            return new_center
        
        # Smooth the position
        smooth_x = int(self.smoothing_factor * self.current_center[0] + 
                      (1 - self.smoothing_factor) * new_center[0])
        smooth_y = int(self.smoothing_factor * self.current_center[1] + 
                      (1 - self.smoothing_factor) * new_center[1])
        
        return (smooth_x, smooth_y)

    def calculate_direction(self, center):
        """Calculate object direction relative to frame center for servo control"""
        if self.frame_center is None:
            return
        
        frame_cx, frame_cy = self.frame_center
        obj_x, obj_y = center
        
        # Calculate horizontal direction
        x_diff = obj_x - frame_cx
        if abs(x_diff) < 50:
            self.direction_x = "CENTER"
        elif x_diff > 0:
            self.direction_x = "RIGHT"
        else:
            self.direction_x = "LEFT"
        
        # Calculate vertical direction
        y_diff = obj_y - frame_cy
        if abs(y_diff) < 50:
            self.direction_y = "CENTER"
        elif y_diff > 0:
            self.direction_y = "DOWN"
        else:
            self.direction_y = "UP"

    def track_using_stored_features(self, frame):
        """Track object with smooth position updates"""
        if not self.tracking_active or self.tracker is None:
            return None

        # Extract features from current frame
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        kp, desc = self.sift.detectAndCompute(gray, None)

        if desc is None or len(desc) < 2:
            # Return last known position for continuity
            if self.current_center:
                return {
                    'center': self.current_center,
                    'direction_x': self.direction_x,
                    'direction_y': self.direction_y,
                    'tracking_quality': 'poor'
                }
            return None

        try:
            # Match features
            matches = self.flann.knnMatch(self.tracker['template_desc'], desc, k=2)
            
            # Apply ratio test
            good_matches = []
            for match_pair in matches:
                if len(match_pair) == 2:
                    m, n = match_pair
                    if m.distance < 0.75 * n.distance:
                        good_matches.append(m)

            if len(good_matches) >= self.min_matches:
                # Get matched points
                src_pts = np.float32([self.tracker['template_kp'][m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
                dst_pts = np.float32([kp[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
                
                # Find homography
                H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
                
                if H is not None:
                    # Transform original bbox
                    x, y, w, h = self.tracker['original_bbox']
                    corners = np.float32([[x, y], [x+w, y], [x+w, y+h], [x, y+h]]).reshape(-1, 1, 2)
                    transformed_corners = cv2.perspectiveTransform(corners, H)
                    
                    # Calculate new center
                    new_center = np.mean(transformed_corners, axis=0).astype(int)[0]
                    
                    # Apply smoothing
                    self.previous_center = self.current_center
                    self.current_center = self.smooth_position(tuple(new_center))
                    
                    # Calculate direction for servo control
                    self.calculate_direction(self.current_center)
                    
                    return {
                        'center': self.current_center,
                        'corners': transformed_corners,
                        'direction_x': self.direction_x,
                        'direction_y': self.direction_y,
                        'matches': np.sum(mask) if mask is not None else len(good_matches),
                        'tracking_quality': 'good'
                    }
            
            # Poor tracking - return smoothed last position
            if self.current_center:
                return {
                    'center': self.current_center,
                    'direction_x': self.direction_x,
                    'direction_y': self.direction_y,
                    'tracking_quality': 'poor'
                }
                    
        except Exception as e:
            print(f"Tracking error: {e}")
        
        return None

    def reset_tracker(self):
        """Reset tracker"""
        self.tracker = None
        self.tracking_active = False
        self.tracker_id += 1
        self.current_center = None
        self.previous_center = None
        self.direction_x = "CENTER"
        self.direction_y = "CENTER"

def find_largest_target_object(objects, labels, target_object, scale_x, scale_y):
    """Find the largest bounding box of target object"""
    largest_obj = None
    largest_area = 0
    
    for obj in objects:
        label = labels.get(obj.id, '')
        if label != target_object:
            continue
            
        bbox = obj.bbox.scale(scale_x, scale_y)
        area = (bbox.xmax - bbox.xmin) * (bbox.ymax - bbox.ymin)
        
        if area > largest_area:
            largest_area = area
            largest_obj = {
                'bbox': bbox,
                'label': label,
                'area': area
            }
    
    return largest_obj

def main():
    # Initialize MobileNet interpreter
    interpreter = make_interpreter(MODEL_PATH)
    interpreter.allocate_tensors()
    labels = read_label_file(LABEL_PATH)
    inference_size = input_size(interpreter)

    # Connect to shared memory
    try:
        shm_picam = shared_memory.SharedMemory(name="picam_frame")
        shm_tof_rgb = shared_memory.SharedMemory(name="tof_rgb_frame")
        shm_tof_depth = shared_memory.SharedMemory(name="tof_depth_frame")
        shm_tof_confidence = shared_memory.SharedMemory(name="tof_confidence_frame")
    except FileNotFoundError:
        print("Shared memory not found. Run transmitter first.")
        exit()

    # Initialize tracker
    tracker = SimpleSmoothTracker()

    # Initialize text input system
    command_queue = queue.Queue()
    text_listener = TextInputListener(command_queue)
    
    # Start text input in separate thread
    text_thread = threading.Thread(target=text_listener.listen_for_commands)
    text_thread.daemon = True
    text_thread.start()

    print("=== ToF Object Detection with Obstacle Avoidance ===")
    print("Type any COCO object name to start tracking")
    print("Obstacles and surfaces will be detected automatically")

    # System state
    target_object = None
    detection_phase = False
    waiting_for_command = True
    
    # Frame rate matching
    last_process_time = time.time()
    process_interval = 0.1  # 10 FPS for ToF processing

    try:
        while True:
            current_time = time.time()
            
            # Get frames from shared memory
            picam_frame = np.frombuffer(shm_picam.buf, dtype=np.uint8).reshape(CAMERA_RES[1], CAMERA_RES[0], 3).copy()
            tof_rgb_frame = np.frombuffer(shm_tof_rgb.buf, dtype=np.uint8).reshape(CAMERA_RES[1], CAMERA_RES[0], 3).copy()
            tof_depth_frame = np.frombuffer(shm_tof_depth.buf, dtype=np.uint16).reshape(CAMERA_RES[1], CAMERA_RES[0]).copy()
            tof_confidence_frame = np.frombuffer(shm_tof_confidence.buf, dtype=np.uint8).reshape(CAMERA_RES[1], CAMERA_RES[0]).copy()
            
            # Create separate working copies for each window
            tof_display = tof_rgb_frame.copy()
            picam_display = picam_frame.copy()
            
            # Process at reduced frame rate to match ToF processing
            if current_time - last_process_time >= process_interval:
                last_process_time = current_time
                
                # Detect obstacles and surfaces from ToF data
                obstacles, obstacle_mask = detect_obstacles_and_surfaces(tof_rgb_frame, 
                                                                        tof_depth_frame.astype(np.float32), 
                                                                        tof_confidence_frame.astype(np.float32))
                
                # Draw obstacles on ToF frame
                for obstacle in obstacles:
                    x, y, w, h = obstacle['bbox']
                    # Draw bounding rectangle
                    cv2.rectangle(tof_display, (x, y), (x+w, y+h), (0, 0, 255), 2)  # Red for obstacles
                    cv2.putText(tof_display, "OBSTACLE", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                    
                    # Draw the contour (green outline like in rough.py)
                    cv2.drawContours(tof_display, [obstacle['contour']], -1, (0, 255, 0), 2)
                
                # Show obstacle mask for debugging
                cv2.imshow("Obstacle Mask", obstacle_mask)
                
                # Check for text commands
                if not command_queue.empty():
                    command = command_queue.get()
                    
                    if command == 'STOP':
                        break
                    elif command == 'RESET':
                        tracker.reset_tracker()
                        target_object = None
                        detection_phase = False
                        waiting_for_command = True
                        print("System reset. Waiting for new text command...")
                    elif command in label_to_id:
                        target_object = command
                        detection_phase = True
                        waiting_for_command = False
                        tracker.reset_tracker()
                        print(f"Text command received: Tracking '{target_object}'")
                
                # PHASE 0: Waiting for text command
                if waiting_for_command:
                    cv2.putText(tof_display, "Waiting for text command...", (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                    cv2.putText(tof_display, "Type object name in terminal", (10, 50), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                
                # PHASE 1: Detection using overlay
                elif detection_phase and not tracker.tracking_active and target_object:
                    # Create overlay for detection
                    tof_shifted = shift_image(tof_rgb_frame, SHIFT_X, SHIFT_Y)
                    picam_aligned, tof_aligned = ensure_same_shape(picam_frame, tof_shifted)
                    overlay = cv2.addWeighted(picam_aligned, 1 - OVERLAY_ALPHA, tof_aligned, OVERLAY_ALPHA, 0)
                    
                    # Resize overlay for MobileNet
                    rgb_resized = cv2.resize(overlay, inference_size)
                    rgb_resized = cv2.cvtColor(rgb_resized, cv2.COLOR_BGR2RGB)
                    
                    # Run MobileNet inference
                    run_inference(interpreter, rgb_resized.tobytes())
                    objs = get_objects(interpreter, THRESHOLD)[:TOP_K]
                    
                    height, width, _ = overlay.shape
                    scale_x, scale_y = width / inference_size[0], height / inference_size[1]

                    # Find the largest target object
                    largest_obj = find_largest_target_object(objs, labels, target_object, scale_x, scale_y)
                    
                    if largest_obj:
                        bbox = largest_obj['bbox']
                        x0, y0, x1, y1 = int(bbox.xmin), int(bbox.ymin), int(bbox.xmax), int(bbox.ymax)
                        
                        # Convert to (x, y, w, h) format
                        tracker_bbox = (x0, y0, x1 - x0, y1 - y0)
                        
                        # Initialize tracker
                        success = tracker.initialize_tracker(tracker_bbox, overlay, largest_obj['label'])
                        if success:
                            detection_phase = False
                            print(f"Object '{target_object}' detected! Starting tracking...")
                    
                    # Show detection status
                    cv2.putText(tof_display, f"Detecting {target_object}...", (10, 100), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

                # PHASE 2: Tracking on ToF frame
                elif tracker.tracking_active:
                    # Track object on ToF frame
                    result = tracker.track_using_stored_features(tof_rgb_frame)
                    
                    if result:
                        # Draw target tracking box (GREEN)
                        color = (0, 255, 0) if result['tracking_quality'] == 'good' else (0, 255, 255)
                        cv2.circle(tof_display, result['center'], 8, color, -1)
                        
                        if 'corners' in result:
                            corners = np.int32(result['corners']).reshape((-1, 1, 2))
                            cv2.polylines(tof_display, [corners], True, color, 2)
                        
                        # Add target label
                        cv2.putText(tof_display, f"TARGET: {target_object.upper()}", 
                                   (result['center'][0]-50, result['center'][1]-20), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                        
                        # Direction info
                        direction_text = f"Target: X:{result['direction_x']} Y:{result['direction_y']}"
                        cv2.putText(tof_display, direction_text, (10, 30), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                        
                        # Print servo control info
                        if result['direction_x'] != "CENTER" or result['direction_y'] != "CENTER":
                            print(f"Target Control: X={result['direction_x']}, Y={result['direction_y']}")

            # Display frames in separate windows
            cv2.imshow("PiCamera", picam_display)
            cv2.imshow("ToF with Detection", tof_display)
            
            # Optional: Show depth visualization
            if tof_depth_frame.max() > 0:
                depth_display = (tof_depth_frame / tof_depth_frame.max() * 255).astype(np.uint8)
                cv2.imshow("Depth Data", depth_display)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        print("Stopped by user.")

    finally:
        text_listener.stop()
        shm_picam.close()
        shm_tof_rgb.close()
        shm_tof_depth.close()
        shm_tof_confidence.close()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
