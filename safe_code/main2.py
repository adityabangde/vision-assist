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
SHM_FRAME_SHAPE = (300, 300, 3)
SHM_MASK_SHAPE = (180, 240)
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

last_clear_area = None
last_update_time = 0
current_side = None


# Global Bluetooth connection
esp32_bt = None

# Fix 1: Add smoothing to angle sending
last_sent_angle = None
angle_threshold = 2.0  # Only send if angle changed by more than 2 degrees

last_send_time = 0
send_interval = 0.50  # Send max every 50ms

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
##print(label_to_id)

# Global tracking variables
sift = cv2.SIFT_create(nfeatures=2500)
FLANN_INDEX_KDTREE = 1
index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
search_params = dict(checks=30)
flann = cv2.FlannBasedMatcher(index_params, search_params)

template_kp = None
template_desc = None
tracking_active = False
current_center = None
original_bbox = None

detection_phase = False

initial_search_yaw = None
search_complete = False
no_object_sent = False

def bluetooth_thread():
    global detection_phase
    esp32 = ESP32Bluetooth("ESP32_Robot")
    detection_phase = True
    
    if esp32.connect():
##        detection_phase = True
        print("Bluetooth connected - starting main program")
        bt_connected.set()  # Signal main thread to continue
        
        try:
            while True:
                # Handle queued commands
                if not bt_send_queue.empty():
                    command = bt_send_queue.get_nowait()
                    esp32.send(command)
                
##                # Optional: receive data
##                data = esp32.receive()
##                if data:
##                    print(f"Received: {data}")
                
                time.sleep(0.001)
                
        except KeyboardInterrupt:
            esp32.close()
    else:
        print("Bluetooth connection failed")

def send_angle_to_esp32(angle):
    """Send servo angle via thread"""
    global last_sent_angle, last_send_time
    
    current_time = time.time()
    if current_time - last_send_time < send_interval:
        return True
    
    command = f"SERVO:{angle:.0f}"
    
    if bt_connected.is_set():
        last_send_time = current_time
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

def track_object_with_mpu(center_x, frame_width=240, object_in_frame=True):
    """Track object position using MPU9250 and remember last known angle"""
    global mpu, object_screen_angle, cal_servo_angle

    if center_x < 0:
        center_x =0
    if center_x > 300:
        center_x = 300
    
    if mpu is None:
        mpu = MPU9250()
    
    current_yaw = mpu.get_yaw()
    
    if center_x is not None and center_x != 0 and object_in_frame:
        
        object_screen_angle = 0 - (center_x - 300/2) * (54.0 / 300)
        cal_servo_angle = 90 - object_screen_angle
    
    # When object is not in frame
    else:
        tem_angle = 90 - object_screen_angle
        cal_servo_angle = tem_angle + current_yaw
        
    send_angle_to_esp32(cal_servo_angle)

##def add_mask_contours(frame, mask_frame):
##    """Add convex hull contours from mask to frame and highlight stable clear areas with 50+ column width threshold"""
##    
##    # Apply fixed shift to mask
##    mask_shifted = shift_image(mask_frame, SHIFT_X, SHIFT_Y)
##    
##    # Resize mask to match frame size
##    mask_resized = cv2.resize(mask_shifted, (frame.shape[1], frame.shape[0]))
##    
##    # Find contours and draw convex hulls
##    contours, _ = cv2.findContours(mask_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
##    
##    # Get x-ranges of all significant contours
##    occupied_ranges = []
##    
##    for cnt in contours:
##        area = cv2.contourArea(cnt)
##        if area > 20:
##            hull = cv2.convexHull(cnt)
##            cv2.drawContours(frame, [hull], -1, (0, 255, 0), 2)
##            
##            # Get x-range of this contour
##            x_coords = hull[:, 0, 0]
##            x_min, x_max = np.min(x_coords), np.max(x_coords)
##            
##            # Add some padding to obstacle ranges to be more conservative
##            padding = 10
##            x_min = max(0, x_min - padding)
##            x_max = min(frame.shape[1], x_max + padding)
##            
##            occupied_ranges.append((x_min, x_max))
##    
##    # Debug: Print occupied ranges
##    print(f"Debug - Occupied ranges: {occupied_ranges}")
##    
##    return frame, occupied_ranges
##
##
##def cal_clear_area(frame, occupied_ranges, t_object):
##    global last_clear_area, last_update_time, current_side
##    
##    # Update clear area only every 1 second (more stable)
##    current_time = time.time()
##    if current_time - last_update_time > 1:
##        
##        # Merge overlapping occupied ranges first
##        if occupied_ranges:
##            # Sort by start position
##            occupied_ranges.sort()
##            merged_ranges = []
##            
##            for start, end in occupied_ranges:
##                if not merged_ranges or start > merged_ranges[-1][1]:
##                    # No overlap with previous range
##                    merged_ranges.append((start, end))
##                else:
##                    # Overlap detected, merge with previous range
##                    merged_ranges[-1] = (merged_ranges[-1][0], max(merged_ranges[-1][1], end))
##            
##            occupied_ranges = merged_ranges
##        
##        print(f"Debug - Merged occupied ranges: {occupied_ranges}")
##        
##        # Find all clear areas (gaps between occupied ranges)
##        height, width = frame.shape[:2]
##        center_x = width // 2
##        clear_areas = []
##        margin = 20  # Safety margin from edges
##        
##        # Check area from start (with margin) to first obstacle
##        if occupied_ranges:
##            first_obstacle_start = occupied_ranges[0][0]
##            if first_obstacle_start > margin:  # There's space before first obstacle
##                clear_width = first_obstacle_start - margin
##                if clear_width >= 50:  # 50-column threshold
##                    clear_areas.append((margin, first_obstacle_start))
##                    print(f"Debug - Clear area before first obstacle: ({margin}, {first_obstacle_start})")
##        else:
##            # No obstacles, entire width is clear
##            clear_width = width - (2 * margin)  # Margins on both sides
##            if clear_width >= 50:
##                clear_areas.append((margin, width - margin))
##                print(f"Debug - Entire area clear: ({margin}, {width - margin})")
##        
##        # Check gaps between consecutive obstacles
##        for i in range(len(occupied_ranges) - 1):
##            gap_start = occupied_ranges[i][1]  # End of current obstacle
##            gap_end = occupied_ranges[i + 1][0]  # Start of next obstacle
##            
##            gap_width = gap_end - gap_start
##            if gap_width >= 50:  # 50-column threshold
##                clear_areas.append((gap_start, gap_end))
##                print(f"Debug - Clear gap between obstacles: ({gap_start}, {gap_end})")
##        
##        # Check area from last obstacle to end (with margin)
##        if occupied_ranges:
##            last_obstacle_end = occupied_ranges[-1][1]
##            if last_obstacle_end < (width - margin):  # There's space after last obstacle
##                clear_width = (width - margin) - last_obstacle_end
##                if clear_width >= 50:  # 50-column threshold
##                    clear_areas.append((last_obstacle_end, width - margin))
##                    print(f"Debug - Clear area after last obstacle: ({last_obstacle_end}, {width - margin})")
##
##        print(f"Debug - All clear areas: {clear_areas}")
##        
##        # Find clear area closest to target object
##        if clear_areas and t_object:
##            t_x, t_y = t_object
##            closest_area = None
##            min_distance = float('inf')
##            
##            for x_start, x_end in clear_areas:
##                area_center_x = (x_start + x_end) // 2
##                distance = abs(area_center_x - t_x)
##                
##                if distance < min_distance:
##                    min_distance = distance
##                    closest_area = (x_start, x_end)
##            
##            # Determine side based on closest area
##            if closest_area:
##                area_center_x = (closest_area[0] + closest_area[1]) // 2
##                new_side = 'left' if area_center_x < (width // 2) else 'right'
##                last_clear_area = closest_area
##                current_side = new_side
##                print(f"Debug - Selected clear area: {closest_area}, side: {new_side}")
##        elif clear_areas and not t_object:
##            # If no target object, choose the largest clear area
##            largest_area = max(clear_areas, key=lambda x: x[1] - x[0])
##            area_center_x = (largest_area[0] + largest_area[1]) // 2
##            new_side = 'left' if area_center_x < (width // 2) else 'right'
##            last_clear_area = largest_area
##            current_side = new_side
##            print(f"Debug - No target, selected largest clear area: {largest_area}, side: {new_side}")
##        else:
##            # No clear areas found
##            last_clear_area = None
##            current_side = None
##            print("Debug - No clear areas found")
##        
##        last_update_time = current_time
##    
##    # Draw the stored clear area and calculate center point
##    center_point = None
##    if last_clear_area:
##        x_start, x_end = last_clear_area
##        height = frame.shape[0]
##        
##        # Validate that the clear area is still valid (not overlapping with current obstacles)
##        area_valid = True
##        for occ_start, occ_end in occupied_ranges:
##            # Check if clear area overlaps with any occupied range
##            if not (x_end <= occ_start or x_start >= occ_end):  # Ranges overlap
##                area_valid = False
##                print(f"Debug - Clear area ({x_start}, {x_end}) overlaps with obstacle ({occ_start}, {occ_end})")
##                break
##        
##        if area_valid:
##            # Calculate center point of the red marking
##            center_x = (x_start + x_end) // 2
##            center_point = (center_x, height // 2)  # Center vertically
##            
##            # Highlight from top to bottom (full height)
##            overlay = frame.copy()
##            cv2.rectangle(overlay, (x_start, 0), (x_end, height - 1), (0, 0, 255), -1)
##            frame[:] = cv2.addWeighted(overlay, 0.3, frame, 0.7, 0)
##            
##            # Draw center dot
##            cv2.circle(frame, center_point, 5, (255, 255, 255), -1)  # White center dot
##            
##            # Add side indicator text
##            side_text = f"NAV: {current_side.upper()}" if current_side else "NAV: CLEAR"
##            cv2.putText(frame, side_text, (10, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
##            
##            # Add width info
##            width_text = f"WIDTH: {x_end - x_start}px"
##            cv2.putText(frame, width_text, (10, height - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
##        else:
##            # Clear area is no longer valid, reset
##            last_clear_area = None
##            current_side = None
##            center_point = None
##
##    return frame, center_point
            
def add_mask_contours(frame, mask_frame):
    """Add convex hull contours from mask to frame and highlight stable clear areas with 50+ column width threshold"""
    
    # Apply fixed shift to mask
    mask_shifted = shift_image(mask_frame, SHIFT_X, SHIFT_Y)
    
    # Resize mask to match frame size
    mask_resized = cv2.resize(mask_shifted, (frame.shape[1], frame.shape[0]))
    
    # Find contours and draw convex hulls
    contours, _ = cv2.findContours(mask_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Get x-ranges of all significant contours
    occupied_ranges = []
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 20:
            hull = cv2.convexHull(cnt)
            cv2.drawContours(frame, [hull], -1, (0, 255, 0), 2)
            
            # Get x-range of this contour
            x_coords = hull[:, 0, 0]
            x_min, x_max = np.min(x_coords), np.max(x_coords)
            occupied_ranges.append((x_min, x_max))
      
    return frame, occupied_ranges

def cal_clear_area(frame, occupied_ranges, t_object):

    global last_clear_area, last_update_time, current_side
    
    # Update clear area only every 1.5 seconds (more stable)
    current_time = time.time()
    if current_time - last_update_time > 1:
        
        # Sort occupied ranges by x_min
        occupied_ranges.sort()
        
        # Find all clear areas (gaps between occupied ranges)
        height, width = frame.shape[:2]
        center_x = width // 2
        clear_areas = []
        
        # Check area from start (10px margin) to first obstacle
        if occupied_ranges:
            if occupied_ranges[0][0] > 20:
                clear_width = occupied_ranges[0][0] - 20
                if clear_width >= 50:  # 50-column threshold
                    clear_areas.append((20, occupied_ranges[0][0]))
        else:
            # No obstacles, entire width is clear
            clear_width = width - 20  # 10px margin on each side
            if clear_width >= 50:  # 50-column threshold
                clear_areas.append((20, width - 20))
        
        # Check gaps between obstacles
        for i in range(len(occupied_ranges) - 1):
            gap_start = occupied_ranges[i][1]  # End of current obstacle
            gap_end = occupied_ranges[i + 1][0]  # Start of next obstacle      
            
            gap_width = gap_end - gap_start
            if not gap_width < 0:
                if gap_width >= 50:  # 50-column threshold
                    clear_areas.append((gap_start, gap_end))
            else:
                continue
        
        # Check area from last obstacle to end (10px margin)
        if occupied_ranges:
            clear_width = (width - 20) - occupied_ranges[-1][1]
            if clear_width >= 50:  # 50-column threshold
                clear_areas.append((occupied_ranges[-1][1], width - 10))

        print(clear_areas)
        
        # Find clear area closest to t_object
        if clear_areas and t_object:
            t_x, t_y = t_object
            closest_area = None
            min_distance = float('inf')
            
            for x_start, x_end in clear_areas:
                area_center_x = (x_start + x_end) // 2
                distance = abs(area_center_x - t_x)
                
                if distance < min_distance:
                    min_distance = distance
                    closest_area = (x_start, x_end)
            
            # Determine side based on closest area
            if closest_area:
                area_center_x = (closest_area[0] + closest_area[1]) // 2
                new_side = 'left' if area_center_x < 150 else 'right'
                last_clear_area = closest_area
                current_side = new_side
        
        last_update_time = current_time
    
    # Draw the stored clear area and calculate center point
    center_point = None
    if last_clear_area:
        x_start, x_end = last_clear_area
        height = frame.shape[0]
        
        # Calculate center point of the red marking
        center_x = (x_start + x_end) // 2
        center_point = (center_x, 150) # frame height is 300 so center will be 150
        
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
    global tracking_active, current_center, original_bbox, detection_phase
    target_object = []
    object_extract = "chair"
    center = None  # Default in case tracking fails or not yet active

    # Start Bluetooth thread
    bt_thread = threading.Thread(target=bluetooth_thread, daemon=True)
    bt_thread.start()

    # Wait for Bluetooth connection before proceeding
    print("Waiting for Bluetooth connection...")
    
    interpreter = make_interpreter(MODEL_PATH)
    interpreter.allocate_tensors()
    inference_size = input_size(interpreter)

    # Connect to shared memory
    try:
        shm_rgb = shared_memory.SharedMemory(name=SHM_RGB_NAME)
        shm_mask = shared_memory.SharedMemory(name=SHM_MASK_NAME)
    except FileNotFoundError:
        print("Shared memory not found. Run surface detection first.")
        return

    frame_np = np.ndarray(SHM_FRAME_SHAPE, dtype=np.uint8, buffer=shm_rgb.buf)
    mask_np = np.ndarray(SHM_MASK_SHAPE, dtype=np.uint8, buffer=shm_mask.buf)

    # Initialize recognizer
    recognizer = sr.Recognizer()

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
    
    try:
        while True:
            # Get frames from shared memory
            rgb_frame = frame_np.copy()
            mask_frame = mask_np.copy()
            
            # Add mask contours to RGB frame
            frame_with_contours, occupied_ranges = add_mask_contours(rgb_frame, mask_frame)
 
            height, width, _ = frame_with_contours.shape
            
            if detection_phase and not tracking_active:
                rgb_resized = cv2.cvtColor(frame_with_contours, cv2.COLOR_BGR2RGB)
                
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
                        
                        # Call MPU tracking with proper parameters
                        track_object_with_mpu(center[0], width, object_in_frame)
                        
                    else:
                        # Center is None but we still have tracking info
                        track_object_with_mpu(0, width, object_in_frame)
                else:
                    # No result from tracking
                    track_object_with_mpu(0, width, False)
                                
            cv2.putText(frame_with_contours, f"Tracking: {object_extract}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            final_frame, _ = cal_clear_area(frame_with_contours, occupied_ranges, center)

            display_frame = cv2.resize(final_frame, (240, 180))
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

if __name__ == '__main__':
    main()
