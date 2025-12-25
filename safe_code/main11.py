import pyrealsense2 as rs
import cv2
import time
import queue
import threading
import numpy as np
from mpu9250 import MPU9250
import speech_recognition as sr
from esp32_ble import ESP32Bluetooth
from pycoral.adapters.common import input_size
from pycoral.adapters.detect import get_objects
from pycoral.utils.edgetpu import make_interpreter, run_inference


# ===== Vision Configuration =====
MODEL_PATH = 'efficientdet_lite2_448_ptq_edgetpu.tflite'
TOP_K = 10
THRESHOLD = 0.3
MIN_MATCHES = 8  # Reduced for more reliable matching
EXPAND_PIXELS = 15  # Small expansion to reduce background

# Intel RealSense D435 Configuration
DEPTH_WIDTH = 640
DEPTH_HEIGHT = 480
COLOR_WIDTH = 640
COLOR_HEIGHT = 480
FPS = 30

# Processing frame size (for TPU and display)
PROCESS_WIDTH = 448
PROCESS_HEIGHT = 448

mpu = None
object_screen_angle = 0
cal_servo_angle = 180

last_angle = 0
total_rotation = 0

last_clear_area = None
last_update_time = 0
last_update_time_mpu = 0
current_side = None

# Navigation globals
target_world_angle = None
search_mode = True

# Global Bluetooth connection
esp32_bt = None
angle_threshold = 2.0
last_send_time = 0
last_send_time_string = 0
send_interval = 0.10
bt_send_queue = queue.Queue()
bt_connected = threading.Event()

#close window
show_preview = True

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

label_to_id = {v.lower(): k for k, v in coco_labels.items()}

# Single object tracking variables
sift = cv2.SIFT_create(nfeatures=800)
FLANN_INDEX_KDTREE = 1
index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
search_params = dict(checks=30)
flann = cv2.FlannBasedMatcher(index_params, search_params)

# Core tracking variables for the SINGLE target object
target_template_kp = None
target_template_desc = None
current_center = None
original_bbox = None
target_id = None  # Unique identifier for our specific target

# Tracking parameters
last_detection_time = 0
detection_interval = 3.0  # Check for detections every 3 seconds (reduced frequency)
feature_match_threshold = 0.75  # Stricter matching (increased from 0.65)
object_match_distance_threshold = 80  # Tighter distance requirement (reduced from 100)
tracking_lost_frames = 0
max_lost_frames = 15  # Allow more lost frames before reset (increased from 10)

voice_recog = False
tracking_active = False
detection_phase = True

initial_search_yaw = None
search_complete = False
no_object_sent = False

def classify_vertical_surfaces_vectorized(depth_data, max_distance=4.0, window_size=8, step_size=2, depth_tolerance=0.03):
    """
    Optimized vectorized version for vertical surface detection
    """
    h, w = depth_data.shape
    classification_mask = np.zeros((h, w), dtype=np.uint8)
    
    # Create invalid mask once
    invalid_mask = (depth_data > max_distance) | (depth_data == 0)
    
    # Pre-compute all x-coordinates to process
    x_coords = np.arange(0, w, step_size)
    
    # Pre-compute all window start positions
    window_starts = np.arange(h - window_size, -1, -window_size)
    
    # Early exit if no valid coordinates
    if len(x_coords) == 0:
        return classification_mask
        
    # Extract all relevant columns at once (batch operation)
    depth_subset = depth_data[:, x_coords]  # Shape: (h, num_cols)
    invalid_subset = invalid_mask[:, x_coords]  # Shape: (h, num_cols)
    
    # Check which columns are entirely invalid (vectorized - do this once)
    entirely_invalid_cols = np.all(invalid_subset, axis=0)  # Shape: (num_cols,)
    
    # Process each window position
    for window_start in window_starts:
        window_end = window_start + window_size
        
        # Get window data for all columns (batch extraction)
        window_depths = depth_subset[window_start:window_end, :]  # (window_size, num_cols)
        window_invalid = invalid_subset[window_start:window_end, :]  # (window_size, num_cols)
        
        # Vectorized validity check for all columns
        has_invalid_in_window = np.any(window_invalid, axis=0)  # (num_cols,)
        valid_cols = ~(has_invalid_in_window | entirely_invalid_cols)
        
        if not np.any(valid_cols):
            continue
        
        # Vectorized depth range calculation for all valid columns
        valid_depths = window_depths[:, valid_cols]  # (window_size, num_valid_cols)
        depth_ranges = np.ptp(valid_depths, axis=0)  # (num_valid_cols,) - batch ptp operation
        
        # Find which valid columns are vertical (vectorized comparison)
        is_vertical = depth_ranges <= depth_tolerance
        
        # Get x-coordinates of vertical columns
        valid_x_coords = x_coords[valid_cols]
        vertical_x_coords = valid_x_coords[is_vertical]
        
        # Mark vertical regions in classification mask
        for x in vertical_x_coords:
            classification_mask[window_start:window_end, x] = 255
            # Fill adjacent pixel for thicker detection
            if x + 1 < w:
                classification_mask[window_start:window_end, x + 1] = 255
    
    return classification_mask

def detect_obstacles_by_distance(depth_data, obstacle_distance=6.0):
    """Distance-based obstacle detection"""
    obstacle_mask = np.zeros(depth_data.shape, dtype=np.uint8)
    valid_pixels = (depth_data > 0) & (depth_data < obstacle_distance)
    obstacle_mask[valid_pixels] = 255
    return obstacle_mask

def create_obstacle_contours(mask, min_area=100):
    """Create contours from obstacle mask"""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    obstacle_contours = []
    for contour in contours:
        if cv2.contourArea(contour) > min_area:
            hull = cv2.convexHull(contour)
            obstacle_contours.append(hull)
    
    return obstacle_contours

def bluetooth_thread():
    global voice_recog
    esp32 = ESP32Bluetooth("ESP32_Robot")
    
    if esp32.connect():
        voice_recog = False
        print("Bluetooth connected - starting main program")
        bt_connected.set()
        
        try:
            while True:
                if not bt_send_queue.empty():
                    command = bt_send_queue.get_nowait()
                    esp32.send(command)
                time.sleep(0.001)
        except KeyboardInterrupt:
            esp32.close()
    else:
        print("Bluetooth connection failed")

def send_angle_to_esp32(angle):
    global last_send_time
    current_time = time.time()
    if current_time - last_send_time < send_interval:
        return True
    
    command = f"SERVO:{angle:.0f}"
    if bt_connected.is_set():
        last_send_time = current_time
        bt_send_queue.put(command)
        return True
    return False

def send_string_to_esp32(message):
    global last_send_time_string
    current_time = time.time()
    if current_time - last_send_time_string < send_interval:
        return True
    
    command = f"MSG:{message}"
    if bt_connected.is_set():
        last_send_time_string = current_time
        bt_send_queue.put(command)
        return True
    return False

def extract_target_features(bbox, frame):
    """
    Extract features from the specific target object with minimal background
    """
    global target_template_kp, target_template_desc
    
    x, y, w, h = bbox
    frame_h, frame_w = frame.shape[:2]
    
    # Very minimal expansion to focus on object only
    expand_x = min(EXPAND_PIXELS, w // 6)
    expand_y = min(EXPAND_PIXELS, h // 6)
    
    x_exp = max(0, x - expand_x)
    y_exp = max(0, y - expand_y)
    w_exp = min(frame_w - x_exp, w + 2 * expand_x)
    h_exp = min(frame_h - y_exp, h + 2 * expand_y)
    
    expanded_roi = frame[y_exp:y_exp+h_exp, x_exp:x_exp+w_exp].copy()
    
    if expanded_roi.size == 0:
        return False
    
    gray = cv2.cvtColor(expanded_roi, cv2.COLOR_BGR2GRAY)
    
    # Create a mask that focuses on the center 70% of the bounding box
    if w > 20 and h > 20:
        mask = np.zeros(gray.shape, dtype=np.uint8)
        center_w = int(w * 0.7)
        center_h = int(h * 0.7)
        start_x = expand_x + (w - center_w) // 2
        start_y = expand_y + (h - center_h) // 2
        end_x = start_x + center_w
        end_y = start_y + center_h
        
        # Ensure mask coordinates are within bounds
        start_x = max(0, start_x)
        start_y = max(0, start_y)
        end_x = min(mask.shape[1], end_x)
        end_y = min(mask.shape[0], end_y)
        
        mask[start_y:end_y, start_x:end_x] = 255
        kp, desc = sift.detectAndCompute(gray, mask)
    else:
        kp, desc = sift.detectAndCompute(gray, None)
    
    if desc is None or len(desc) < MIN_MATCHES:
        return False
    
    # Adjust keypoint coordinates to global frame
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
    
    target_template_kp = adjusted_kp
    target_template_desc = desc
    return True

def find_target_by_features(frame):
    """
    Use feature matching to find our specific target object in the frame
    Returns center and bbox if found, None otherwise
    """
    global target_template_kp, target_template_desc, current_center, original_bbox
    
    if target_template_desc is None:
        return None, None, 0
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    kp, desc = sift.detectAndCompute(gray, None)
    
    if desc is None or len(desc) < MIN_MATCHES:
        return None, None, 0
    
    try:
        matches = flann.knnMatch(target_template_desc, desc, k=2)
        
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < feature_match_threshold * n.distance:
                    good_matches.append(m)
        
        match_ratio = len(good_matches) / len(target_template_desc)
        
        if len(good_matches) >= MIN_MATCHES:
            src_pts = np.float32([target_template_kp[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            
            H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
            
            if H is not None:
                x, y, w, h = original_bbox
                corners = np.float32([[x, y], [x+w, y], [x+w, y+h], [x, y+h]]).reshape(-1, 1, 2)
                transformed_corners = cv2.perspectiveTransform(corners, H)
                
                new_center = np.mean(transformed_corners, axis=0).astype(int)[0]
                
                # Calculate bounding box from transformed corners
                x_coords = transformed_corners[:, 0, 0]
                y_coords = transformed_corners[:, 0, 1]
                bbox = {
                    'x': int(np.min(x_coords)),
                    'y': int(np.min(y_coords)),
                    'w': int(np.max(x_coords) - np.min(x_coords)),
                    'h': int(np.max(y_coords) - np.min(y_coords))
                }
                
                # Validate bbox is reasonable
                if bbox['w'] > 10 and bbox['h'] > 10 and bbox['w'] < 350 and bbox['h'] < 350:
                    return tuple(new_center), bbox, match_ratio
                
    except Exception as e:
        print(f"Feature matching error: {e}")
    
    return None, None, 0

def validate_detection_with_features(detection_bbox, frame):
    """
    Check if a detected object matches our target using feature comparison
    Returns True if it's likely the same object
    """
    if target_template_desc is None:
        return True  # If no template yet, accept any detection
    
    # Extract features from the detection
    det_x, det_y, det_w, det_h = detection_bbox
    
    # Quick sanity check on bbox size
    if det_w < 10 or det_h < 10 or det_w > 250 or det_h > 250:
        return False
    
    try:
        # Extract features from this detection area
        roi = frame[det_y:det_y+det_h, det_x:det_x+det_w].copy()
        if roi.size == 0:
            return False
            
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        kp, desc = sift.detectAndCompute(gray_roi, None)
        
        if desc is None or len(desc) < MIN_MATCHES//2:
            return False
        
        # Match against our target template
        matches = flann.knnMatch(target_template_desc, desc, k=2)
        
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < feature_match_threshold * n.distance:
                    good_matches.append(m)
        
        match_ratio = len(good_matches) / len(target_template_desc)
        
        # Consider it a match if we have decent feature similarity
        return match_ratio > 0.20 and len(good_matches) >= MIN_MATCHES//2  # Increased threshold
        
    except Exception as e:
        return False

def find_all_target_objects(objects, labels, target_object, scale_x, scale_y):
    """
    Find all objects of the target type, sorted by area (largest first)
    """
    target_objects = []
    
    for obj in objects:
        label = labels.get(obj.id, '')
        if label != target_object:
            continue
            
        bbox = obj.bbox.scale(scale_x, scale_y)
        area = (bbox.xmax - bbox.xmin) * (bbox.ymax - bbox.ymin)
        
        target_objects.append({
            'bbox': bbox,
            'label': label,
            'area': area
        })
    
    # Sort by area (largest first)
    target_objects.sort(key=lambda x: x['area'], reverse=True)
    return target_objects

def track_specific_object(frame, target_object, interpreter, inference_size):
    """
    Main tracking function that maintains identity of a single specific object
    """
    global current_center, last_detection_time, tracking_lost_frames
    global target_template_kp, target_template_desc, original_bbox
    
    current_time = time.time()
    height, width = frame.shape[:2]
    
    # Step 1: Try feature-based tracking first (every frame)
    feature_center, feature_bbox, feature_confidence = find_target_by_features(frame)
    
    # Step 2: Run object detection less frequently, rely more on features
    detection_bbox = None
    detection_center = None
    run_detection = (current_time - last_detection_time > detection_interval or 
                    target_template_desc is None)  # Only run if no template or time interval passed
    
    if run_detection:
        # Run object detection
        rgb_resized = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        run_inference(interpreter, rgb_resized.tobytes())
        objs = get_objects(interpreter, THRESHOLD)[:TOP_K]
        
        scale_x, scale_y = width / inference_size[0], height / inference_size[1]
        
        # Get all objects of target type
        all_targets = find_all_target_objects(objs, coco_labels, target_object, scale_x, scale_y)
        
        # If we have a template, validate each detection against our target
        if target_template_desc is not None and all_targets:
            for target_obj in all_targets:
                bbox = target_obj['bbox']
                det_x0, det_y0 = int(bbox.xmin), int(bbox.ymin)
                det_x1, det_y1 = int(bbox.xmax), int(bbox.ymax)
                detection_bbox_coords = (det_x0, det_y0, det_x1 - det_x0, det_y1 - det_y0)
                
                # Check if this detection matches our target features
                if validate_detection_with_features(detection_bbox_coords, frame):
                    detection_bbox = bbox
                    detection_center = (det_x0 + (det_x1-det_x0)//2, det_y0 + (det_y1-det_y0)//2)
                    break
        
        # If no template yet, take the largest detection
        elif all_targets:
            bbox = all_targets[0]['bbox']  # Largest one
            det_x0, det_y0 = int(bbox.xmin), int(bbox.ymin)
            det_x1, det_y1 = int(bbox.xmax), int(bbox.ymax)
            detection_bbox = bbox
            detection_center = (det_x0 + (det_x1-det_x0)//2, det_y0 + (det_y1-det_y0)//2)
        
        last_detection_time = current_time
    
    # Step 3: Decide which result to use
    final_center = None
    final_bbox = None
    object_in_frame = False
    
    # Priority 1: If both feature and detection agree (close to each other)
    if (feature_center and detection_center and 
        np.linalg.norm(np.array(feature_center) - np.array(detection_center)) < object_match_distance_threshold):
        
        final_center = feature_center  # Use more precise feature tracking
        final_bbox = feature_bbox
        object_in_frame = True
        tracking_lost_frames = 0
        
        # Update template with detection if confidence is good
        if feature_confidence > 0.4:  # Increased threshold for template updates
            det_x0, det_y0 = int(detection_bbox.xmin), int(detection_bbox.ymin)
            det_x1, det_y1 = int(detection_bbox.xmax), int(detection_bbox.ymax)
            new_bbox = (det_x0, det_y0, det_x1 - det_x0, det_y1 - det_y0)
            extract_target_features(new_bbox, frame)
            original_bbox = new_bbox
    
    # Priority 2: Use feature tracking if available and no conflicting detection
    elif feature_center and feature_confidence > 0.25:  # Slightly increased threshold
        final_center = feature_center
        final_bbox = feature_bbox
        object_in_frame = True
        tracking_lost_frames = 0
    
    # Priority 3: Use detection if feature tracking failed
    elif detection_center:
        final_center = detection_center
        det_x0, det_y0 = int(detection_bbox.xmin), int(detection_bbox.ymin)
        det_x1, det_y1 = int(detection_bbox.xmax), int(detection_bbox.ymax)
        final_bbox = {
            'x': det_x0, 'y': det_y0,
            'w': det_x1 - det_x0, 'h': det_y1 - det_y0
        }
        object_in_frame = True
        tracking_lost_frames = 0
        
        # Update template if this is a new detection or template is old
        if target_template_desc is None or feature_confidence < 0.15:  # Stricter condition
            new_bbox = (det_x0, det_y0, det_x1 - det_x0, det_y1 - det_y0)
            if extract_target_features(new_bbox, frame):
                original_bbox = new_bbox
    
    # Priority 4: Nothing found
    else:
        tracking_lost_frames += 1
        object_in_frame = False
        
        # Keep last known center for a few frames
        if tracking_lost_frames < max_lost_frames:
            final_center = current_center
        else:
            final_center = None
    
    # Update current center
    if final_center:
        current_center = final_center
    
    return final_center, final_bbox, object_in_frame

def check_target_overlap(center, depth_frame_rs):
    """Check if target object is close enough using RealSense depth frame and return depth data"""
    if center is None:
        return False, 0.0
    
    # Get target center coordinates
    target_x, target_y = center
    
    # Ensure coordinates are within bounds for 448x448 frame
    target_x = max(0, min(448, target_x))
    target_y = max(0, min(448, target_y))
    
    # Scale coordinates back to original depth frame size (640x480)
    # Since we resized from 640x480 to 448x448
    orig_x = int(target_x * (DEPTH_WIDTH / PROCESS_WIDTH))
    orig_y = int(target_y * (DEPTH_HEIGHT / PROCESS_HEIGHT))
    
    # Ensure scaled coordinates are within original frame bounds
    orig_x = max(0, min(DEPTH_WIDTH - 1, orig_x))
    orig_y = max(0, min(DEPTH_HEIGHT - 1, orig_y))
    
    # Get depth at target center point using RealSense depth frame (in meters)
    target_depth_meters = depth_frame_rs.get_distance(orig_x, orig_y)
    
    # Debug information
##    print(f"Target coordinates: ({target_x}, {target_y}) -> Original: ({orig_x}, {orig_y})")
##    print(f"Target depth: {target_depth_meters:.3f} meters")
    
    # Check if target is close enough (depth < 1.0m)
    target_reached = target_depth_meters > 0 and target_depth_meters < 1.0
    
    if target_reached:
        print(f"TARGET REACHED! Depth: {target_depth_meters:.3f}m")
    
    return target_reached, target_depth_meters

def check_360_rotation(current_angle, last_angle, total_rotation):
    current_angle = (current_angle + 180) % 360 - 180
    last_angle = (last_angle + 180) % 360 - 180

    delta = current_angle - last_angle
    if delta > 180:
        delta -= 360
    elif delta < -180:
        delta += 360

    total_rotation += delta

    completed = False
    if abs(total_rotation) >= 360:
        completed = True
        total_rotation = 0

    return current_angle, total_rotation, completed

def track_object_with_mpu(center_x, frame_width=448, object_in_frame=True, red_area_center=None, occupied_ranges=[], bbox=None, depth_frame_rs=None):
    """Simplified navigation logic with amplified servo motion"""
    global mpu, object_screen_angle, cal_servo_angle, target_world_angle, search_mode, last_angle, total_rotation, last_update_time_mpu
    
    SERVO_AMPLIFIER = 1.8
    
    if not hasattr(track_object_with_mpu, 'fixed_servo_direction'):
        track_object_with_mpu.fixed_servo_direction = None
    
    current_yaw = mpu.get_yaw()
    
    # Check if target reached - pass the full center coordinates and get depth data
    target_reached = False
    target_depth_meters = 0.0
    
    if bbox and center_x is not None and depth_frame_rs is not None:
        # Create center tuple from center_x (assuming center_y is middle of frame)
        center_coords = (center_x, 224)  # Use middle of 448px height as y coordinate
        target_reached, target_depth_meters = check_target_overlap(center_coords, depth_frame_rs)
        
##        # Display depth information on console
##        if target_depth_meters > 0:
##            print(f"Target object depth: {target_depth_meters:.3f} meters")
    
    if target_reached:
        print(f"TARGET REACHED! Final depth: {target_depth_meters:.3f}m")
        object_screen_angle = 0 - (center_x - 448/2) * (87.0 / 448)
        amplified_angle = object_screen_angle * SERVO_AMPLIFIER
        cal_servo_angle = 90 + amplified_angle
        cal_servo_angle = max(0, min(180, cal_servo_angle))
        send_angle_to_esp32(cal_servo_angle)
        return
    
    # Priority 2: Follow red area if visible
    if red_area_center is not None:
        red_center_x = red_area_center[0]
        red_screen_angle = 0 - (red_center_x - 448/2) * (87.0 / 448)
        amplified_red_angle = red_screen_angle * SERVO_AMPLIFIER
        cal_servo_angle = 90 + amplified_red_angle
        cal_servo_angle = max(0, min(180, cal_servo_angle))
        search_mode = False
    
    # Priority 3: Target visible - update angle and set direction
    elif center_x is not None and center_x != 0 and object_in_frame and not red_area_center:
        object_screen_angle = 0 - (center_x - 448/2) * (87.0 / 448)
        
        current_time_mpu = time.time()
        if current_time_mpu - last_update_time_mpu > 1:
            mpu.reset_yaw()
            last_update_time_mpu = current_time_mpu
        
        if object_screen_angle > 5:
            cal_servo_angle = 180
            track_object_with_mpu.fixed_servo_direction = 180
        elif object_screen_angle < -5:
            cal_servo_angle = 0
            track_object_with_mpu.fixed_servo_direction = 0
        else:
            cal_servo_angle = 90
            track_object_with_mpu.fixed_servo_direction = 90
        
        search_mode = True
    
    # Priority 4: Neither target nor red area visible
    else:
        target_world_angle = object_screen_angle - current_yaw
        
        if track_object_with_mpu.fixed_servo_direction is not None:
            cal_servo_angle = track_object_with_mpu.fixed_servo_direction
        else:
            if target_world_angle > 5:
                cal_servo_angle = 180
            elif target_world_angle < -5:
                cal_servo_angle = 0
            else:
                cal_servo_angle = 90
        
        search_mode = False
    
    send_angle_to_esp32(cal_servo_angle)

def add_obstacle_contours(frame, mask_frame):
    """Add obstacle contours from mask to frame"""
    contours, _ = cv2.findContours(mask_frame, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    occupied_ranges = []
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 6370:
            hull = cv2.convexHull(cnt)
            cv2.drawContours(frame, [hull], -1, (0, 255, 0), 2)
            
            x_coords = hull[:, 0, 0]
            x_min, x_max = np.min(x_coords), np.max(x_coords)
            
            padding = 10
            x_min = max(0, x_min - padding)
            x_max = min(frame.shape[1], x_max + padding)
            
            occupied_ranges.append((x_min, x_max))
    
    return frame, occupied_ranges

def cal_clear_area(frame, occupied_ranges, target_screen_x=None, target_world_angle=None):
    """Calculate clear area based on target position"""
    global last_clear_area, last_update_time, current_side
    
    # Merge overlapping ranges
    merged_ranges = []
    if occupied_ranges:
        occupied_ranges.sort()
        for start, end in occupied_ranges:
            if not merged_ranges or start > merged_ranges[-1][1]:
                merged_ranges.append((start, end))
            else:
                merged_ranges[-1] = (merged_ranges[-1][0], max(merged_ranges[-1][1], end))
    
    height, width = frame.shape[:2]
    clear_areas = []
    margin = 5
    
    # Find clear areas
    if merged_ranges:
        if merged_ranges[0][0] > margin:
            clear_width = merged_ranges[0][0] - margin
            if clear_width >= 50:
                clear_areas.append((margin, merged_ranges[0][0]))
        
        for i in range(len(merged_ranges) - 1):
            gap_start = merged_ranges[i][1]
            gap_end = merged_ranges[i + 1][0]
            gap_width = gap_end - gap_start
            if gap_width >= 50:
                clear_areas.append((gap_start, gap_end))
        
        if merged_ranges[-1][1] < (width - margin):
            clear_width = (width - margin) - merged_ranges[-1][1]
            if clear_width >= 50:
                clear_areas.append((merged_ranges[-1][1], width - margin))
    else:
        clear_width = width - (2 * margin)
        if clear_width >= 50:
            clear_areas.append((margin, width - margin))
    
    # Update selection every 1 second
    current_time = time.time()
    if current_time - last_update_time > 1:
        if clear_areas:
            target_x_estimate = None
            
            if target_screen_x is not None and target_screen_x > 0:
                target_x_estimate = target_screen_x
            elif target_world_angle is not None:
                target_x_estimate = 224 - (target_world_angle * 448 / 87.0)
                target_x_estimate = max(0, min(width, target_x_estimate))
            
            if target_x_estimate is not None:
                closest_area = min(clear_areas, key=lambda area: abs((area[0] + area[1]) // 2 - target_x_estimate))
            else:
                closest_area = max(clear_areas, key=lambda area: area[1] - area[0])
                
            area_center_x = (closest_area[0] + closest_area[1]) // 2
            last_clear_area = closest_area
            current_side = 'left' if area_center_x < (width // 2) else 'right'
        else:
            last_clear_area = None
            current_side = None
        
        last_update_time = current_time
    
    # Draw clear area
    center_point = None
    if last_clear_area:
        x_start, x_end = last_clear_area
        height = frame.shape[0]
        
        center_x = (x_start + x_end) // 2
        center_point = (center_x, 224)
        
        overlay = frame.copy()
        cv2.rectangle(overlay, (x_start, 0), (x_end, height - 1), (0, 0, 255), -1)
        frame[:] = cv2.addWeighted(overlay, 0.3, frame, 0.7, 0)
        
        cv2.circle(frame, center_point, 5, (255, 255, 255), -1)
        
        side_text = f"NAV: {current_side.upper()}" if current_side else "NAV: CLEAR"
        cv2.putText(frame, side_text, (10, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    return frame, center_point

def exclude_target_from_obstacles(occupied_ranges, target_bbox, margin=30):
    """Remove obstacles that are completely inside target bounding box"""
    if not target_bbox:
        return occupied_ranges
    
    target_left = target_bbox['x'] - margin
    target_right = target_bbox['x'] + target_bbox['w'] + margin
    
    filtered_ranges = []
    for start, end in occupied_ranges:
        # Keep obstacle only if it's NOT completely inside target area
        if not (start >= target_left and end <= target_right):
            filtered_ranges.append((start, end))
    
    return filtered_ranges

def main():
    global tracking_active, current_center, original_bbox, voice_recog, mpu, detection_phase
    global target_template_kp, target_template_desc, tracking_lost_frames, target_id, show_preview
    
    target_object = []
    object_extract = "chair"
    target_found = False
    last_angle_init = 0
    total_rotation_init = 0
    done_init = False

    if mpu is None:
        mpu = MPU9250()

    # Start Bluetooth thread 
    bt_thread = threading.Thread(target=bluetooth_thread, daemon=True)
    bt_thread.start()

    send_angle_to_esp32(180)
    print("Waiting for Bluetooth connection...")
    
    # Initialize TPU interpreter
    interpreter = make_interpreter(MODEL_PATH)
    interpreter.allocate_tensors()
    inference_size = input_size(interpreter)

    # Configure RealSense pipeline
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, DEPTH_WIDTH, DEPTH_HEIGHT, rs.format.z16, FPS)
    config.enable_stream(rs.stream.color, COLOR_WIDTH, COLOR_HEIGHT, rs.format.bgr8, FPS)

    # Start streaming
    profile = pipeline.start(config)

    # Get device and depth sensor for hardware settings
    device = profile.get_device()
    depth_sensor = device.first_depth_sensor()

    # Get depth scale (units) from sensor
    depth_scale = depth_sensor.get_depth_scale()

    # Hardware settings
    depth_sensor.set_option(rs.option.laser_power, 150)  # 0-360

    # Create alignment object to align depth to color
    align_to = rs.stream.color
    align = rs.align(align_to)

    # POST-PROCESSING FILTERS
    decimation = rs.decimation_filter()
    spatial = rs.spatial_filter() 
    temporal = rs.temporal_filter()
    hole_filling = rs.hole_filling_filter()
    depth_to_disparity = rs.disparity_transform(True)
    disparity_to_depth = rs.disparity_transform(False)

    # CONFIDENCE FILTER
    threshold_filter = rs.threshold_filter()
    threshold_filter.set_option(rs.option.min_distance, 0.1)  # Min distance in meters
    threshold_filter.set_option(rs.option.max_distance, 4.0)  # Max distance in meters

    # Initialize recognizer
    recognizer = sr.Recognizer()

    try:
        print("Starting Intel RealSense D435 object detection and tracking...")
        print("Press 'q' to quit, 'r' to reset")
        
        while True:
            # Get frames from RealSense
            frames = pipeline.wait_for_frames()
            
            # Align depth frame to color frame
            aligned_frames = align.process(frames)
            depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()
            
            if not depth_frame or not color_frame:
                continue
            
            # Apply filters to depth frame
            depth_frame_filtered = threshold_filter.process(depth_frame)
            depth_frame_filtered = decimation.process(depth_frame_filtered)
            depth_frame_filtered = depth_to_disparity.process(depth_frame_filtered)
            depth_frame_filtered = spatial.process(depth_frame_filtered)
            depth_frame_filtered = temporal.process(depth_frame_filtered)
            depth_frame_filtered = disparity_to_depth.process(depth_frame_filtered)
            
            # Convert to images
            color_image = np.asanyarray(color_frame.get_data())
            
            # Get depth data in meters (AFTER all filters)
            depth_data_raw = np.asanyarray(depth_frame_filtered.get_data()).astype(np.float32)
            depth_data_m = depth_data_raw * depth_scale
            
            # Resize color and depth to 448x448 for processing
            color_resized = cv2.resize(color_image, (PROCESS_WIDTH, PROCESS_HEIGHT))
            depth_resized = cv2.resize(depth_data_m, (PROCESS_WIDTH, PROCESS_HEIGHT))
            
            # VECTORIZED VERTICAL SURFACE DETECTION
            vertical_obstacles = classify_vertical_surfaces_vectorized(
                depth_resized,
                max_distance=4.0,      # 4 meters max valid distance
                window_size=8,         # 8 pixel window for analysis
                step_size=2,           # Process every 2nd column for speed
                depth_tolerance=0.03   # 3cm tolerance for vertical surfaces
            )
            
            # DISTANCE-BASED obstacle detection
            distance_obstacles = detect_obstacles_by_distance(depth_resized, obstacle_distance=1.0)
            
            # COMBINE both methods
            combined_mask = cv2.bitwise_or(vertical_obstacles, distance_obstacles)
            
            # Add obstacle contours to RGB frame
            frame_with_contours, occupied_ranges = add_obstacle_contours(color_resized, combined_mask)
            
            height, width, _ = frame_with_contours.shape

            # Voice recognition phase
            if voice_recog and not detection_phase:
                detection_phase = True
                voice_recog = False
                target_found = False
                show_preview = True
                
                print("Voice recognition active")

                try:
                    with sr.Microphone(device_index=None) as source:
                        print("\nListening for commands...")
                        recognizer.adjust_for_ambient_noise(source, duration=1)
                        while True:
                            try:
                                audio = recognizer.listen(source, timeout=1, phrase_time_limit=3)
                                command = recognizer.recognize_google(audio).lower()
                                print(f"Heard: {command}")
                                
                                target_object = [obj for obj in coco_labels.values() if obj in command]
                                if target_object:
                                    print(f"Detected objects: {', '.join(target_object)}")
                                    object_extract = target_object[0]
                                    detection_phase = True
                                    voice_recog = False
                                    break
                            except sr.WaitTimeoutError:
                                continue
                            except sr.UnknownValueError:
                                print("Could not understand audio")
                            except sr.RequestError:
                                print("Could not request results")  
                                
                except KeyboardInterrupt:
                    print("\nStopping voice detection...")
                except Exception as e:
                    print(f"Error: {str(e)}")
            
            # Detection phase - search for target object to establish identity
            elif detection_phase and not tracking_active:
                final_frame, center_point = cal_clear_area(frame_with_contours, occupied_ranges, None, target_world_angle)
            
                current_yaw = mpu.get_yaw()
                last_angle_init, total_rotation_init, done_init = check_360_rotation(current_yaw, last_angle_init, total_rotation_init)
                
            
                if done_init:
                    send_string_to_esp32("NO TARGET FOUND")
                    detection_phase = False
                    voice_recog = True
                    # Reset all tracking variables
                    current_center = None
                    target_template_kp = None
                    target_template_desc = None
                    original_bbox = None
                    tracking_lost_frames = 0
                    target_id = None
                    show_preview = False
                    cv2.destroyAllWindows()

                # Run object detection to find initial target and establish identity
                rgb_resized = cv2.cvtColor(frame_with_contours, cv2.COLOR_BGR2RGB)
                run_inference(interpreter, rgb_resized.tobytes())
                objs = get_objects(interpreter, THRESHOLD)[:TOP_K]
                
                scale_x, scale_y = width / inference_size[0], height / inference_size[1]
                all_targets = find_all_target_objects(objs, coco_labels, object_extract, scale_x, scale_y)
                
                if all_targets:
                    # Take the largest target as our specific object to track
                    largest_obj = all_targets[0]
                    bbox = largest_obj['bbox']
                    x0, y0, x1, y1 = int(bbox.xmin), int(bbox.ymin), int(bbox.xmax), int(bbox.ymax)
                    
                    original_bbox = (x0, y0, x1 - x0, y1 - y0)
                    
                    # Extract features to establish object identity
                    if extract_target_features(original_bbox, frame_with_contours):
                        tracking_active = True
                        detection_phase = False
                        current_center = (x0 + (x1-x0)//2, y0 + (y1-y0)//2)
                        tracking_lost_frames = 0
                        target_id = f"{object_extract}_{current_center[0]}_{current_center[1]}"  # Unique ID
            
            # Active tracking phase - track the specific identified object
            elif tracking_active:
                if not target_found:
                    send_string_to_esp32("TARGET FOUND")
                    target_found = True
                    
                # Use single-object tracking
                result = track_specific_object(frame_with_contours, object_extract, interpreter, inference_size)
                
                if result and len(result) == 3:
                    center, bbox, object_in_frame = result
                    
                    if center and isinstance(center, tuple) and len(center) == 2:
                        # Draw tracking info with identity
                        print(f"Obstacles BEFORE target filtering: {occupied_ranges}")
                        occupied_ranges = exclude_target_from_obstacles(occupied_ranges, bbox)
                        print(f"Obstacles AFTER target filtering: {occupied_ranges}")
                         
                        cv2.circle(frame_with_contours, center, 8, (255, 0, 0), -1)
                        cv2.putText(frame_with_contours, f"TARGET: {object_extract.upper()}", 
                                   (center[0]-50, center[1]-20), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
                        
                        # Show lost frames counter if tracking is struggling
                        if tracking_lost_frames > 0:
                            cv2.putText(frame_with_contours, f"Lost: {tracking_lost_frames}", 
                                       (center[0]-50, center[1]+35), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 165, 255), 1)
                        
                        if bbox:
                            cv2.rectangle(frame_with_contours, (bbox['x'], bbox['y']), 
                                        (bbox['x'] + bbox['w'], bbox['y'] + bbox['h']), (255, 0, 0), 2)
                        
                        # Get clear area center point
                        final_frame, center_point = cal_clear_area(frame_with_contours, occupied_ranges, 
                                          center[0] if object_in_frame else None, 
                                          target_world_angle)
                        
                        # Call navigation with original RealSense depth frame for accurate depth measurement
                        track_object_with_mpu(center[0], width, object_in_frame, center_point, occupied_ranges, bbox, depth_frame)
                        
                    else:
                        # Get clear area center point
                        final_frame, center_point = cal_clear_area(frame_with_contours, occupied_ranges, None, target_world_angle)
                        
                        # Center is None but we still have tracking info
                        track_object_with_mpu(0, width, object_in_frame, center_point, occupied_ranges, None, depth_frame)
                        
                        # If we've lost tracking for too long, reset to detection
                        if tracking_lost_frames >= max_lost_frames:
                            tracking_active = False
                            detection_phase = True
                            current_center = None
                            target_template_kp = None
                            target_template_desc = None
                            original_bbox = None
                            tracking_lost_frames = 0
                            target_id = None
            
            else:
                # Not in any active mode, just display
                final_frame, center_point = cal_clear_area(frame_with_contours, occupied_ranges, None, target_world_angle)
                                                
            # Display status with target identity info
            status_text = "IDLE"
            status_color = (128, 128, 128)
            
            if voice_recog:
                status_text = "LISTENING"
                status_color = (0, 255, 255)
            elif detection_phase:
                status_text = f"SEARCHING: {object_extract.upper()}"
                status_color = (0, 165, 255)
            elif tracking_active:
                status_text = f"TRACKING: {object_extract.upper()}"
                if target_id:
                    status_text += f" (ID: {target_id[:15]}...)"  # Truncate long IDs
                status_color = (0, 255, 0)
            
            cv2.putText(frame_with_contours, status_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 2)
            
            # Show tracking stats
            if tracking_active:
                stats_text = f"Lost frames: {tracking_lost_frames}/{max_lost_frames}"
                cv2.putText(frame_with_contours, stats_text, (10, 50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

            # Use the frame with clear area overlay if available
            if 'final_frame' in locals():
                display_frame = cv2.resize(final_frame, (240, 180))
            else:
                display_frame = cv2.resize(frame_with_contours, (240, 180))

            if show_preview:
                cv2.imshow('Intel RealSense D435 Object Tracking', display_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):  # Reset tracking
                tracking_active = False
                detection_phase = False
                voice_recog = True
                current_center = None
                target_template_kp = None
                target_template_desc = None
                original_bbox = None
                tracking_lost_frames = 0
                target_id = None
                object_extract = ""
                print("Reset - ready for new voice command")

    except KeyboardInterrupt:
        pass
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
