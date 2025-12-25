import cv2
import time
import queue
import threading
import numpy as np
from mpu9250 import MPU9250
import speech_recognition as sr
from esp32_ble import ESP32Bluetooth
from multiprocessing import shared_memory
from pycoral.adapters.common import input_size
from pycoral.adapters.detect import get_objects
from pycoral.utils.edgetpu import make_interpreter, run_inference


# ===== Vision Configuration =====
MODEL_PATH = 'mobilenet_ssd_v2_coco_quant_postprocess_edgetpu.tflite'
SHM_RGB_NAME = 'rgb_frame'
SHM_MASK_NAME = 'obstacle_mask'
DEPTH_NAME = 'filtered_depth'
SHM_FRAME_SHAPE = (300, 300, 3)
SHM_MASK_SHAPE = (180, 240)
DEPTH_SHAPE = (180, 240)  # Added depth shape
TOP_K = 10
THRESHOLD = 0.3
MIN_MATCHES = 15
EXPAND_PIXELS = 60

# Fixed alignment values
SHIFT_X = 32 - 50  # -18
SHIFT_Y = 45 - 50  # -5

mpu = None
object_screen_angle = 0
cal_servo_angle = 180

last_angle = 0
total_rotation = 0

last_clear_area = None
last_update_time = 0 # non blocking clear area update time on preview
last_update_time_mpu = 0 #non blocking time for mpu update
current_side = None

# Navigation globals
target_world_angle = None
search_mode = True

# Global Bluetooth connection
esp32_bt = None

angle_threshold = 2.0  # Only send if angle changed by more than 2 degrees

last_send_time = 0
last_send_time_string = 0

send_interval = 0.10  # Send max every 50ms

bt_send_queue = queue.Queue()
bt_connected = threading.Event()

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

# Global tracking variables
sift = cv2.SIFT_create(nfeatures=2500)
FLANN_INDEX_KDTREE = 1
index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
search_params = dict(checks=30)
flann = cv2.FlannBasedMatcher(index_params, search_params)

template_kp = None
template_desc = None
current_center = None
original_bbox = None

voice_recog = False
tracking_active = False
detection_phase = False

initial_search_yaw = None
search_complete = False
no_object_sent = False

def bluetooth_thread():
    global voice_recog
    esp32 = ESP32Bluetooth("ESP32_Robot")
    
    if esp32.connect():
        voice_recog = True
        print("Bluetooth connected - starting main program")
        bt_connected.set()  # Signal main thread to continue
        
        try:
            while True:
                # Handle queued commands
                if not bt_send_queue.empty():
                    command = bt_send_queue.get_nowait()
                    esp32.send(command)
                
                time.sleep(0.001)
                
        except KeyboardInterrupt:
            esp32.close()
    else:
        print("Bluetooth connection failed")

def send_angle_to_esp32(angle):
    """Send servo angle via thread"""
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
    """Send string message via thread"""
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
    
def shift_image(image, shift_x, shift_y):
    """Shift image using affine transform."""
    M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
    shifted = cv2.warpAffine(image, M, (image.shape[1], image.shape[0]))
    return shifted

def extract_template_features(bbox, frame):
    global template_kp, template_desc
    
    x, y, w, h = bbox
    frame_h, frame_w = frame.shape[:2]
    
    expand_x = max(EXPAND_PIXELS, w // 2)
    expand_y = max(EXPAND_PIXELS, h // 2)
    
    x_exp = max(0, x - expand_x)
    y_exp = max(0, y - expand_y)
    w_exp = min(frame_w - x_exp, w + 2 * expand_x)
    h_exp = min(frame_h - y_exp, h + 2 * expand_y)
    
    expanded_roi = frame[y_exp:y_exp+h_exp, x_exp:x_exp+w_exp].copy()
    
    if expanded_roi.size == 0:
        return False
        
    gray = cv2.cvtColor(expanded_roi, cv2.COLOR_BGR2GRAY)
    kp, desc = sift.detectAndCompute(gray, None)
    
    if desc is None or len(desc) < MIN_MATCHES:
        return False
        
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
    
    template_kp = adjusted_kp
    template_desc = desc
    return True

def track_object(frame):
    global current_center
    
    if not tracking_active or template_desc is None:
        return None

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    kp, desc = sift.detectAndCompute(gray, None)

    if desc is None or len(desc) < 2:
        return current_center, None, False  # Always return 3 values

    try:
        matches = flann.knnMatch(template_desc, desc, k=2)
        
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < 0.7 * n.distance:
                    good_matches.append(m)

        object_in_frame = len(good_matches) >= MIN_MATCHES

        if len(good_matches) >= MIN_MATCHES:
            src_pts = np.float32([template_kp[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            
            H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
            
            if H is not None:
                x, y, w, h = original_bbox
                corners = np.float32([[x, y], [x+w, y], [x+w, y+h], [x, y+h]]).reshape(-1, 1, 2)
                transformed_corners = cv2.perspectiveTransform(corners, H)
                
                new_center = np.mean(transformed_corners, axis=0).astype(int)[0]
                
                if current_center is None:
                    current_center = tuple(new_center)
                else:
                    current_center = (
                        int(0.1 * current_center[0] + 0.9 * new_center[0]),
                        int(0.1 * current_center[1] + 0.9 * new_center[1])
                    )
                
                x_coords = transformed_corners[:, 0, 0]
                y_coords = transformed_corners[:, 0, 1]
                bbox = {
                    'x': int(np.min(x_coords)),
                    'y': int(np.min(y_coords)),
                    'w': int(np.max(x_coords) - np.min(x_coords)),
                    'h': int(np.max(y_coords) - np.min(y_coords))
                }
                
                return current_center, bbox, object_in_frame
                    
    except Exception:
        pass
    
    # Always return 3 values: center, bbox, object_in_frame
    return None, None, False

def find_largest_object(objects, labels, target_object, scale_x, scale_y):
    largest_obj = None
    largest_area = 0
    
    for obj in objects:
        label = labels.get(obj.id, '')
        if label != target_object:
            continue
        else:
            print("target is in the list")
            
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

def check_target_overlap(center, bbox, occupied_ranges, mask_frame, depth_frame):
    """Check if target object overlaps with occupied areas using actual depth data"""
    if not center or not bbox or mask_frame is None or depth_frame is None:
        return False
    
    # Get target bounding box
    target_x_min = bbox['x']
    target_x_max = bbox['x'] + bbox['w']
    target_y_min = bbox['y'] 
    target_y_max = bbox['y'] + bbox['h']
    
    # Apply same shift and resize as mask processing
    mask_shifted = shift_image(mask_frame, SHIFT_X, SHIFT_Y)
    mask_resized = cv2.resize(mask_shifted, (300, 300))  # Match frame size
    
    # Resize depth frame to match
    depth_resized = cv2.resize(depth_frame, (300, 300))
    
    # Ensure bbox is within frame bounds
    target_x_min = max(0, target_x_min)
    target_x_max = min(300, target_x_max)
    target_y_min = max(0, target_y_min)
    target_y_max = min(300, target_y_max)
    
    if target_x_min >= target_x_max or target_y_min >= target_y_max:
        return False
    
    # Get mask region within target bbox
    mask_roi = mask_resized[target_y_min:target_y_max, target_x_min:target_x_max]
    
    # Check if any obstacle pixels exist within target area
    obstacle_pixels_in_bbox = np.sum(mask_roi > 0)
    total_bbox_pixels = bbox['w'] * bbox['h']
    
    # If no obstacles in bbox, target not reached
    if obstacle_pixels_in_bbox == 0:
        return False
    
    # Need significant overlap (at least 30% of bbox)
    overlap_percentage = obstacle_pixels_in_bbox / total_bbox_pixels
    if overlap_percentage < 0.3:
        return False
    
    # Get depth of obstacles INSIDE the target bbox
    depth_roi = depth_resized[target_y_min:target_y_max, target_x_min:target_x_max]
    obstacles_in_bbox_mask = mask_roi > 0
    
    if np.any(obstacles_in_bbox_mask):
        obstacles_in_bbox_depths = depth_roi[obstacles_in_bbox_mask]
        obstacles_in_bbox_depths = obstacles_in_bbox_depths[obstacles_in_bbox_depths > 0]
        
        if len(obstacles_in_bbox_depths) > 0:
            avg_depth_in_bbox = np.mean(obstacles_in_bbox_depths)
        else:
            return False
    else:
        return False
    
    # Get depth of ALL obstacles in the frame (general obstacle depth)
    all_obstacles_mask = mask_resized > 0
    if np.any(all_obstacles_mask):
        all_obstacles_depths = depth_resized[all_obstacles_mask]
        all_obstacles_depths = all_obstacles_depths[all_obstacles_depths > 0]
        
        if len(all_obstacles_depths) > 0:
            avg_depth_all_obstacles = np.mean(all_obstacles_depths)
        else:
            return False
    else:
        return False
    
    # Compare depths
    depth_difference = abs(avg_depth_in_bbox - avg_depth_all_obstacles)
    depth_threshold = 150  # millimeters (adjust as needed)
    
    print(f"Depth in bbox: {avg_depth_in_bbox:.0f}mm, All obstacles: {avg_depth_all_obstacles:.0f}mm, Diff: {depth_difference:.0f}mm")
    
    # Logic: If obstacle depth inside bbox is similar to general obstacle depth,
    # it means the target itself is being detected as an obstacle (we've reached it)
    if depth_difference <= depth_threshold:
        return True
    else:
        # If depth in bbox is significantly different from general obstacles,
        # the target is at a different depth (either closer or farther)
        if avg_depth_in_bbox < avg_depth_all_obstacles:
            print("Target is closer than obstacles but not reached yet")
        else:
            print("Target is farther than obstacles - not reached")
        return False

def check_360_rotation(current_angle, last_angle, total_rotation):
    # Normalize angle to [-180, 180]
    current_angle = (current_angle + 180) % 360 - 180
    last_angle = (last_angle + 180) % 360 - 180

    # Calculate delta with wraparound handling
    delta = current_angle - last_angle
    if delta > 180:
        delta -= 360
    elif delta < -180:
        delta += 360

    # Update total rotation
    total_rotation += delta

    # Check if full rotation is complete
    completed = False
    if abs(total_rotation) >= 360:
        completed = True
        total_rotation = 0  # Reset after full turn

    return current_angle, total_rotation, completed

def track_object_with_mpu(center_x, frame_width=240, object_in_frame=True, red_area_center=None, occupied_ranges=[], bbox=None, mask_frame=None, depth_frame=None):
    """Simplified navigation logic with amplified servo motion"""
    global mpu, object_screen_angle, cal_servo_angle, target_world_angle, search_mode, last_angle, total_rotation, last_update_time_mpu
    
    # Servo motion amplifier - increase for more noticeable movements
    SERVO_AMPLIFIER = 1.8  # Amplify servo movements by 100%
    
    # Static variable to store fixed servo direction when target is seen
    if not hasattr(track_object_with_mpu, 'fixed_servo_direction'):
        track_object_with_mpu.fixed_servo_direction = None
    
    if center_x is not None:
        if center_x < 0:
            center_x = 0
        if center_x > 300:
            center_x = 300  
    
    current_yaw = mpu.get_yaw()
    
    # Check if target reached (overlapping with obstacles in 2D)
    target_reached = False
    if bbox and mask_frame is not None and center_x is not None and depth_frame is not None:
        target_reached = check_target_overlap((center_x, 150), bbox, occupied_ranges, mask_frame, depth_frame)
    
    if target_reached:
        print("TARGET REACHED!")
        object_screen_angle = 0 - (center_x - 300/2) * (54.0 / 300)
        # Amplify the angle for more noticeable servo movement
        amplified_angle = object_screen_angle * SERVO_AMPLIFIER
        cal_servo_angle = 90 + amplified_angle
        # Clamp servo angle to valid range [0, 180]
        cal_servo_angle = max(0, min(180, cal_servo_angle))
        send_angle_to_esp32(cal_servo_angle)
        return

    # Priority 1: If both target and red area are visible - follow red area
    if center_x is not None and center_x != 0 and object_in_frame and red_area_center:
        # Update target angle when visible
        object_screen_angle = 0 - (center_x - 300/2) * (54.0 / 300)
        
        # Reset yaw when target is visible
        current_time_mpu = time.time()
        if current_time_mpu - last_update_time_mpu > 1:
            mpu.reset_yaw()
            last_update_time_mpu = current_time_mpu
        
        # Follow red area with amplified motion
        red_center_x = red_area_center[0]
        red_screen_angle = 0 - (red_center_x - 300/2) * (54.0 / 300)
        amplified_red_angle = red_screen_angle * SERVO_AMPLIFIER
        cal_servo_angle = 90 + amplified_red_angle
        # Clamp to valid range
        cal_servo_angle = max(0, min(180, cal_servo_angle))
        
        # Update fixed direction based on target position
        if object_screen_angle > 5:  # Target is on left
            track_object_with_mpu.fixed_servo_direction = 180
        elif object_screen_angle < -5:  # Target is on right
            track_object_with_mpu.fixed_servo_direction = 0
        else:  # Target is roughly center
            track_object_with_mpu.fixed_servo_direction = 90
        
        search_mode = False
    
    # Priority 2: If only red area is visible - follow red area
    elif red_area_center is not None:
        red_center_x = red_area_center[0]
        red_screen_angle = 0 - (red_center_x - 300/2) * (54.0 / 300)
        amplified_red_angle = red_screen_angle * SERVO_AMPLIFIER
        cal_servo_angle = 90 + amplified_red_angle
        # Clamp to valid range
        cal_servo_angle = max(0, min(180, cal_servo_angle))
        search_mode = False
    
    # Priority 3: If only target is visible (no red area) - update angle and set fixed direction
    elif center_x is not None and center_x != 0 and object_in_frame and not red_area_center:
        # Update target angle
        object_screen_angle = 0 - (center_x - 300/2) * (54.0 / 300)
        
        # Reset yaw when target is visible
        current_time_mpu = time.time()
        if current_time_mpu - last_update_time_mpu > 1:
            mpu.reset_yaw()
            last_update_time_mpu = current_time_mpu
        
        # Set fixed servo direction based on target position
        if object_screen_angle > 5:  # Target is on left (positive angle)
            cal_servo_angle = 180  # Servo points left
            track_object_with_mpu.fixed_servo_direction = 180
        elif object_screen_angle < -5:  # Target is on right (negative angle)
            cal_servo_angle = 0   # Servo points right
            track_object_with_mpu.fixed_servo_direction = 0
        else:  # Target is roughly in center
            cal_servo_angle = 90  # Servo points center
            track_object_with_mpu.fixed_servo_direction = 90
        
        search_mode = True
    
    # Priority 4: Neither target nor red area visible - use fixed direction or calculate from yaw
    else:
        # Calculate target's world angle based on last known position and current yaw
        # Target world angle = where target was - how much robot has turned
        target_world_angle = object_screen_angle - current_yaw
        
        # Use fixed servo direction if set, otherwise calculate
        if track_object_with_mpu.fixed_servo_direction is not None:
            cal_servo_angle = track_object_with_mpu.fixed_servo_direction
        else:
            # Fallback: point based on calculated world angle
            if target_world_angle > 5:
                cal_servo_angle = 180  # Target is to the left
            elif target_world_angle < -5:
                cal_servo_angle = 0    # Target is to the right
            else:
                cal_servo_angle = 90   # Target is roughly ahead
        
        search_mode = False
    
    send_angle_to_esp32(cal_servo_angle)

def add_mask_contours(frame, mask_frame):
    """Add convex hull contours from mask to frame"""
    
    mask_shifted = shift_image(mask_frame, SHIFT_X, SHIFT_Y)
    mask_resized = cv2.resize(mask_shifted, (frame.shape[1], frame.shape[0]))
    
    contours, _ = cv2.findContours(mask_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    occupied_ranges = []
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 20:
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
    """
    Calculate clear area based on target position (screen or world angle)
    target_screen_x: x-coordinate of target on screen (when visible)
    target_world_angle: angle to target in world coordinates (when not visible)
    """
    global last_clear_area, last_update_time, current_side
    
    # Always merge overlapping ranges for consistency
    merged_ranges = []
    if occupied_ranges:
        occupied_ranges.sort()
        for start, end in occupied_ranges:
            if not merged_ranges or start > merged_ranges[-1][1]:
                merged_ranges.append((start, end))
            else:
                merged_ranges[-1] = (merged_ranges[-1][0], max(merged_ranges[-1][1], end))
    
    # Calculate current clear areas every frame
    height, width = frame.shape[:2]
    clear_areas = []
    margin = 20
    
    # Find all clear areas
    if merged_ranges:
        # Area before first obstacle
        if merged_ranges[0][0] > margin:
            clear_width = merged_ranges[0][0] - margin
            if clear_width >= 50:
                clear_areas.append((margin, merged_ranges[0][0]))
        
        # Gaps between obstacles
        for i in range(len(merged_ranges) - 1):
            gap_start = merged_ranges[i][1]
            gap_end = merged_ranges[i + 1][0]
            gap_width = gap_end - gap_start
            if gap_width >= 50:
                clear_areas.append((gap_start, gap_end))
        
        # Area after last obstacle
        if merged_ranges[-1][1] < (width - margin):
            clear_width = (width - margin) - merged_ranges[-1][1]
            if clear_width >= 50:
                clear_areas.append((merged_ranges[-1][1], width - margin))
    else:
        # No obstacles
        clear_width = width - (2 * margin)
        if clear_width >= 50:
            clear_areas.append((margin, width - margin))
    
    # Update selection only every 1 second for stability
    current_time = time.time()
    if current_time - last_update_time > 1:
        if clear_areas:
            target_x_estimate = None
            
            # Priority 1: Use screen position if target is visible
            if target_screen_x is not None and target_screen_x > 0:
                target_x_estimate = target_screen_x
                
            # Priority 2: Use world angle if target is not visible
            elif target_world_angle is not None:
                # Convert world angle to approximate screen position
                # Using the same formula as object detection: angle = 0 - (x - 150) * (54/300)
                # Solving for x: x = 150 - (angle * 300/54)
                target_x_estimate = 150 - (target_world_angle * 300 / 54.0)
                
                # Clamp to screen bounds
                target_x_estimate = max(0, min(width, target_x_estimate))
            
            # Select clear area
            if target_x_estimate is not None:
                # Find closest clear area to target position
                closest_area = min(clear_areas, key=lambda area: abs((area[0] + area[1]) // 2 - target_x_estimate))
            else:
                # No target info, choose largest clear area (default behavior)
                closest_area = max(clear_areas, key=lambda area: area[1] - area[0])
                
            area_center_x = (closest_area[0] + closest_area[1]) // 2
            last_clear_area = closest_area
            current_side = 'left' if area_center_x < (width // 2) else 'right'
        else:
            last_clear_area = None
            current_side = None
        
        last_update_time = current_time
    
    # Draw the stored clear area and calculate center point
    center_point = None
    if last_clear_area:
        x_start, x_end = last_clear_area
        height = frame.shape[0]
        
        # Calculate center point of the red marking
        center_x = (x_start + x_end) // 2
        center_point = (center_x, 150)  # frame height is 300 so center will be 150
        
        # Highlight from top to bottom (full height)
        overlay = frame.copy()
        cv2.rectangle(overlay, (x_start, 0), (x_end, height - 1), (0, 0, 255), -1)
        frame[:] = cv2.addWeighted(overlay, 0.3, frame, 0.7, 0)
        
        # Draw center dot
        cv2.circle(frame, center_point, 5, (255, 255, 255), -1)  # White center dot
        
        # Add side indicator text
        side_text = f"NAV: {current_side.upper()}" if current_side else "NAV: CLEAR"
        cv2.putText(frame, side_text, (10, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    return frame, center_point

def main():
    global tracking_active, current_center, original_bbox, voice_recog, mpu, detection_phase
    target_object = []
    object_extract = ""
    center = None  # Default in case tracking fails or not yet active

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

    # Wait for Bluetooth connection before proceeding
    print("Waiting for Bluetooth connection...")
    
    interpreter = make_interpreter(MODEL_PATH)
    interpreter.allocate_tensors()
    inference_size = input_size(interpreter)

    # Connect to shared memory
    try:
        shm_rgb = shared_memory.SharedMemory(name=SHM_RGB_NAME)
        shm_mask = shared_memory.SharedMemory(name=SHM_MASK_NAME)
        shm_depth = shared_memory.SharedMemory(name=DEPTH_NAME)
    except FileNotFoundError:
        print("Shared memory not found. Run surface detection first.")
        return

    frame_np = np.ndarray(SHM_FRAME_SHAPE, dtype=np.uint8, buffer=shm_rgb.buf)
    mask_np = np.ndarray(SHM_MASK_SHAPE, dtype=np.uint8, buffer=shm_mask.buf)
    depth_np = np.ndarray(DEPTH_SHAPE, dtype=np.uint16, buffer=shm_depth.buf)  # Fixed depth array

    # Initialize recognizer
    recognizer = sr.Recognizer()

    try:
        while True:
            # Get frames from shared memory
            rgb_frame = frame_np.copy()
            mask_frame = mask_np.copy()
            depth_frame = depth_np.copy()  # Get depth frame copy
            
            # Add mask contours to RGB frame
            frame_with_contours, occupied_ranges = add_mask_contours(rgb_frame, mask_frame)
 
            height, width, _ = frame_with_contours.shape

            if voice_recog and not detection_phase:
                detection_phase = True
                voice_recog = False
                target_found = False
                print("in voice recog")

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
            
            elif detection_phase and not tracking_active:
                rgb_resized = cv2.cvtColor(frame_with_contours, cv2.COLOR_BGR2RGB)

                final_frame, center_point = cal_clear_area(frame_with_contours, occupied_ranges, None, target_world_angle)
            
                current_yaw = mpu.get_yaw()
                last_angle_init, total_rotation_init, done_init = check_360_rotation(current_yaw, last_angle_init, total_rotation_init)
            
                if done_init:
                    send_string_to_esp32("NO TARGET FOUND")
                    detection_phase = False
                    voice_recog = True

                run_inference(interpreter, rgb_resized.tobytes())
                objs = get_objects(interpreter, THRESHOLD)[:TOP_K]
                
                scale_x, scale_y = width / inference_size[0], height / inference_size[1]

                largest_obj = find_largest_object(objs, coco_labels, object_extract, scale_x, scale_y)
                
                if largest_obj:
                    bbox = largest_obj['bbox']
                    x0, y0, x1, y1 = int(bbox.xmin), int(bbox.ymin), int(bbox.xmax), int(bbox.ymax)
                    
                    original_bbox = (x0, y0, x1 - x0, y1 - y0)
                    
                    if extract_template_features(original_bbox, frame_with_contours):
                        tracking_active = True
                        detection_phase = False
                        current_center = (x0 + (x1-x0)//2, y0 + (y1-y0)//2)
            

            elif tracking_active:
                if not target_found:
                    send_string_to_esp32("TARGET FOUND")
                    target_found = True
                    
                result = track_object(frame_with_contours)
                
                if result and len(result) == 3:
                    center, bbox, object_in_frame = result
                    
                    if center and isinstance(center, tuple) and len(center) == 2:
                        cv2.circle(frame_with_contours, center, 8, (255, 0, 0), -1)
                        cv2.putText(frame_with_contours, f"TARGET: {object_extract.upper()}", 
                                   (center[0]-50, center[1]-20), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
                        
                        if bbox:
                            cv2.rectangle(frame_with_contours, (bbox['x'], bbox['y']), 
                                        (bbox['x'] + bbox['w'], bbox['y'] + bbox['h']), (255, 0, 0), 2)
                        
                        # Get clear area center point
                        final_frame, center_point = cal_clear_area(frame_with_contours, occupied_ranges, 
                                          center[0] if object_in_frame else None, 
                                          target_world_angle)
                        
                        # Call navigation with all parameters including depth
                        track_object_with_mpu(center[0], width, object_in_frame, center_point, occupied_ranges, bbox, mask_frame, depth_frame)
                        
                    else:
                        # Get clear area center point
                        final_frame, center_point = cal_clear_area(frame_with_contours, occupied_ranges, None, target_world_angle)
                        
                        # Center is None but we still have tracking info
                        track_object_with_mpu(0, width, object_in_frame, center_point, occupied_ranges, None, mask_frame, depth_frame)
            
            else:
                # Not in tracking mode, still calculate clear area
                continue
                                                
            cv2.putText(frame_with_contours, f"Tracking: {object_extract}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # Use the frame with clear area overlay
            if 'final_frame' in locals():
                display_frame = cv2.resize(final_frame, (240, 180))
            else:
                display_frame = cv2.resize(frame_with_contours, (240, 180))
                
            cv2.imshow('Object Tracking with Obstacles', display_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        shm_rgb.close()
        shm_mask.close()
        shm_depth.close()  # Close depth shared memory

if __name__ == '__main__':
    main()
