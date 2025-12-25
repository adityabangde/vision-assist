import cv2
import time
import queue
import threading
import numpy as np
import pyrealsense2 as rs
from mpu9250 import MPU9250
import speech_recognition as sr
from esp32_ble import ESP32Bluetooth
from pycoral.adapters.common import input_size
from pycoral.adapters.detect import get_objects
from pycoral.utils.edgetpu import make_interpreter, run_inference

MODEL_PATH = 'efficientdet_lite2_448_ptq_edgetpu.tflite'
TARGET_OBJECT = 'chair'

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

# Processing frame size (for TPU and display)
PROCESS_WIDTH = 448
PROCESS_HEIGHT = 448

# Intel RealSense D435 Configuration
DEPTH_WIDTH = 640
DEPTH_HEIGHT = 480
COLOR_WIDTH = 640
COLOR_HEIGHT = 480
FPS = 30

TARGET_OBJECT = 'chair'
THRESHOLD = 0.5
TOP_K = 10

#control_flags
show_preview = True

# Global variables for temporal smoothing
previous_navigation_points = []
temporal_alpha = 0.1  # Higher value = more responsive, lower = more stable

previous_contours = {}  # Store previous contour data
ema_alpha = 0.5  # EMA smoothing factor (0.1-0.5 range, lower = more smoothing)

# Global variables for threading
frame_queue = queue.Queue(maxsize=2)
detection_results = queue.Queue(maxsize=1)
stop_threads = False

# Add these global variables after your existing globals
target_features = None
target_locked = False
frames_without_detection = 0
MAX_FRAMES_WITHOUT_DETECTION = 30  # Reset tracking after 1 second at 30fps
FEATURE_UPDATE_INTERVAL = 3.0  # Update features every 3 seconds
last_feature_update = 0
MIN_FEATURE_MATCHES = 20
MATCH_THRESHOLD = 0.75
SIMILARITY_THRESHOLD = 0.3  # Minimum similarity to consider same object

# Initialize SIFT detector
sift = cv2.SIFT_create(nfeatures=150)

# Add these globals after your existing MPU globals
mpu = None
target_ever_seen = False  # Has target been detected at least once since start/reset
last_yaw_for_360 = None
total_rotation = 0.0
target_completely_lost = False  # Different from feature tracking loss
camera_fov_horizontal = 69.4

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

def process_detection_and_yaw_with_360(current_detections, frame_width):
    """
    Enhanced detection processing with 360° rotation tracking
    Returns: (has_detection, direction_to_target, navigation_mode, status_message)
    """
    global mpu, target_yaw, target_ever_seen, last_yaw_for_360, total_rotation, target_completely_lost
    
    if mpu is None:
        mpu = MPU9250()
    
    current_yaw = mpu.get_yaw()
    has_detection = len(current_detections) > 0
    
    # Check for 360° rotation
    rotation_completed = False
    if last_yaw_for_360 is not None:
        last_yaw_for_360, total_rotation, rotation_completed = check_360_rotation(
            current_yaw, last_yaw_for_360, total_rotation
        )
    else:
        last_yaw_for_360 = current_yaw
    
    # State 1: Target detected
    if has_detection:
        if not target_ever_seen:
            target_ever_seen = True
            print("Target detected for first time!")
        
        target_completely_lost = False
        
        # Update target yaw
        detection = current_detections[0]
        x0, y0, x1, y1 = detection['bbox']
        
        bbox_center_x = (x0 + x1) // 2
        frame_center_x = frame_width // 2
        pixel_offset = bbox_center_x - frame_center_x
        yaw_offset = (pixel_offset / frame_center_x) * (camera_fov_horizontal / 2)
        
        target_yaw = current_yaw + yaw_offset
        
        # Normalize
        if target_yaw > 180:
            target_yaw -= 360
        elif target_yaw < -180:
            target_yaw += 360
        
        # Calculate direction to target
        direction_to_target = target_yaw - current_yaw
        if direction_to_target > 180:
            direction_to_target -= 360
        elif direction_to_target < -180:
            direction_to_target += 360
        
        return has_detection, direction_to_target, "target_present", "Target visible"
    
    # State 2: Target seen before but currently lost
    elif target_ever_seen and not target_completely_lost:
        # Check if 360° rotation completed without finding target
        if rotation_completed:
            print("TARGET LOST - 360° rotation completed without finding target")
            target_yaw = None
            target_ever_seen = False
            target_completely_lost = True
            total_rotation = 0
            return False, None, "no_target_fallback", "Target completely lost"
        
        # Calculate direction to last known target position
        if target_yaw is not None:
            direction_to_target = target_yaw - current_yaw
            if direction_to_target > 180:
                direction_to_target -= 360
            elif direction_to_target < -180:
                direction_to_target += 360
            
            return False, direction_to_target, "target_tracking", f"Searching for target (rotated {abs(total_rotation):.1f}°)"
        
        return False, None, "no_target_fallback", "Target lost, no direction available"
    
    # State 3: No target ever seen OR target completely lost after 360°
    else:
        return False, None, "no_target_fallback", "No target detected"

def extract_robust_features(frame, bbox):
    """Extract comprehensive features from the detected object"""
    x0, y0, x1, y1 = bbox
    
    # Extract ROI with padding
    padding = 15
    roi_x0 = max(0, x0 - padding)
    roi_y0 = max(0, y0 - padding)
    roi_x1 = min(frame.shape[1], x1 + padding)
    roi_y1 = min(frame.shape[0], y1 + padding)
    
    roi = frame[roi_y0:roi_y1, roi_x0:roi_x1]
    if roi.size == 0:
        return None
    
    # Convert to grayscale
    gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    
    # Extract SIFT features
    keypoints, descriptors = sift.detectAndCompute(gray_roi, None)
    
    if descriptors is None or len(descriptors) < MIN_FEATURE_MATCHES:
        return None
    
    # Calculate color histogram for additional verification
    hist_b = cv2.calcHist([roi], [0], None, [32], [0, 256])
    hist_g = cv2.calcHist([roi], [1], None, [32], [0, 256])
    hist_r = cv2.calcHist([roi], [2], None, [32], [0, 256])
    color_hist = np.concatenate([hist_b, hist_g, hist_r]).flatten()
    color_hist = color_hist / (color_hist.sum() + 1e-6)  # Normalize
    
    return {
        'descriptors': descriptors,
        'keypoints': keypoints,
        'roi_offset': (roi_x0, roi_y0),
        'bbox': bbox,
        'color_hist': color_hist,
        'roi_size': (roi_x1 - roi_x0, roi_y1 - roi_y0)
    }

def calculate_object_similarity(features1, features2):
    """Calculate similarity between two feature sets"""
    if features1 is None or features2 is None:
        return 0.0
    
    try:
        # SIFT feature matching
        FLANN_INDEX_KDTREE = 1
        index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
        search_params = dict(checks=50)
        flann = cv2.FlannBasedMatcher(index_params, search_params)
        
        matches = flann.knnMatch(features1['descriptors'], features2['descriptors'], k=2)
        
        # Apply Lowe's ratio test
        good_matches = 0
        total_matches = 0
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                total_matches += 1
                if m.distance < MATCH_THRESHOLD * n.distance:
                    good_matches += 1
        
        feature_similarity = good_matches / max(total_matches, 1)
        
        # Color histogram similarity
        hist1 = features1['color_hist']
        hist2 = features2['color_hist']
        color_similarity = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
        
        # Combined similarity score
        combined_similarity = 0.7 * feature_similarity + 0.3 * max(0, color_similarity)
        
        return combined_similarity
        
    except Exception as e:
        print(f"Similarity calculation error: {e}")
        return 0.0

def find_target_object_by_tracking(frame):
    """Find the locked target object using feature matching"""
    global target_features
    
    if target_features is None:
        return None
    
    # Extract features from current frame
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    keypoints, descriptors = sift.detectAndCompute(gray_frame, None)
    
    if descriptors is None:
        return None
    
    try:
        # Match features using FLANN
        FLANN_INDEX_KDTREE = 1
        index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
        search_params = dict(checks=50)
        flann = cv2.FlannBasedMatcher(index_params, search_params)
        
        matches = flann.knnMatch(target_features['descriptors'], descriptors, k=2)
        
        # Apply Lowe's ratio test
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < MATCH_THRESHOLD * n.distance:
                    good_matches.append(m)
        
        if len(good_matches) >= MIN_FEATURE_MATCHES:
            # Extract matched points
            src_pts = np.float32([target_features['keypoints'][m.queryIdx].pt for m in good_matches])
            dst_pts = np.float32([keypoints[m.trainIdx].pt for m in good_matches])
            
            # Add ROI offset to source points
            roi_offset = target_features['roi_offset']
            src_pts += roi_offset
            
            # Find homography
            H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
            
            if H is not None:
                # Transform original bbox corners
                orig_bbox = target_features['bbox']
                corners = np.float32([
                    [orig_bbox[0], orig_bbox[1]],
                    [orig_bbox[2], orig_bbox[1]], 
                    [orig_bbox[2], orig_bbox[3]],
                    [orig_bbox[0], orig_bbox[3]]
                ]).reshape(-1, 1, 2)
                
                transformed_corners = cv2.perspectiveTransform(corners, H)
                
                # Calculate new bbox
                x_coords = transformed_corners[:, 0, 0]
                y_coords = transformed_corners[:, 0, 1]
                
                new_x0 = max(0, int(np.min(x_coords)))
                new_y0 = max(0, int(np.min(y_coords)))
                new_x1 = min(frame.shape[1], int(np.max(x_coords)))
                new_y1 = min(frame.shape[0], int(np.max(y_coords)))
                
                # Validate bbox
                if (new_x1 - new_x0) > 30 and (new_y1 - new_y0) > 30:
                    return (new_x0, new_y0, new_x1, new_y1)
                    
    except Exception as e:
        print(f"Feature tracking error: {e}")
    
    return None

def identify_target_from_detections(frame, detections):
    """Identify which detection (if any) matches our locked target"""
    global target_features
    
    if target_features is None or not detections:
        return None
    
    best_match = None
    best_similarity = 0
    
    for detection in detections:
        # Extract features from this detection
        detection_features = extract_robust_features(frame, detection['bbox'])
        if detection_features is None:
            continue
        
        # Calculate similarity to our target
        similarity = calculate_object_similarity(target_features, detection_features)
        
        if similarity > best_similarity and similarity > SIMILARITY_THRESHOLD:
            best_similarity = similarity
            best_match = detection
    
    return best_match, best_similarity if best_match else (None, 0)

def smart_object_tracking(frame, detections):
    """Main tracking function with proper object identity"""
    global target_features, target_locked, frames_without_detection, last_feature_update
    
    current_time = time.time()
    
    # Case 1: No target locked yet - lock onto largest detection
    if not target_locked:
        if detections:
            # Get largest detection
            largest_detection = max(detections, key=lambda d: 
                (d['bbox'][2] - d['bbox'][0]) * (d['bbox'][3] - d['bbox'][1]))
            
            # Extract features and lock onto this object
            features = extract_robust_features(frame, largest_detection['bbox'])
            if features:
                target_features = features
                target_locked = True
                frames_without_detection = 0
                last_feature_update = current_time
                return largest_detection['bbox']
        return None
    
    # Case 2: Target locked - try to track it
    
    # First try: Feature-based tracking (works even when object not detected)
    tracked_bbox = find_target_object_by_tracking(frame)
    
    # Second try: Check if any detection matches our target
    matched_detection = None
    similarity_score = 0
    if detections:
        matched_detection, similarity_score = identify_target_from_detections(frame, detections)
    
    # Decision logic
    if tracked_bbox and matched_detection:
        # Both tracking and detection found something
        det_bbox = matched_detection['bbox']
        
        # Check if they agree (close to each other)
        track_center = ((tracked_bbox[0] + tracked_bbox[2]) // 2, (tracked_bbox[1] + tracked_bbox[3]) // 2)
        det_center = ((det_bbox[0] + det_bbox[2]) // 2, (det_bbox[1] + det_bbox[3]) // 2)
        distance = np.sqrt((track_center[0] - det_center[0])**2 + (track_center[1] - det_center[1])**2)
        
        if distance < 80:  # They agree
            frames_without_detection = 0
            
            # Update features periodically with detection
            if (current_time - last_feature_update) > FEATURE_UPDATE_INTERVAL:
                new_features = extract_robust_features(frame, det_bbox)
                if new_features:
                    target_features = new_features
                    last_feature_update = current_time
            
            return det_bbox  # Use detection bbox (more accurate)
        else:
            # They disagree - trust feature tracking if similarity is low
            if similarity_score < 0.5:
                frames_without_detection += 1
                return tracked_bbox
            else:
                # High similarity detection wins
                frames_without_detection = 0
                return det_bbox
    
    elif tracked_bbox:
        # Only feature tracking worked
        frames_without_detection += 1
        return tracked_bbox
    
    elif matched_detection:
        # Only detection worked
        frames_without_detection = 0
        det_bbox = matched_detection['bbox']
        
        # Update features since we found our target again
        new_features = extract_robust_features(frame, det_bbox)
        if new_features:
            target_features = new_features
            last_feature_update = current_time
        
        return det_bbox
    
    else:
        # Nothing found
        frames_without_detection += 1
        
        # Reset tracking if object lost for too long
        if frames_without_detection >= MAX_FRAMES_WITHOUT_DETECTION:
            target_features = None
            target_locked = False
            frames_without_detection = 0
        
        return None

def classify_vertical_surfaces_vectorized(depth_data, max_distance=4.0, window_size=8, step_size=2, depth_tolerance=0.03):
    """Optimized vectorized version for vertical surface detection"""
    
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

def detect_obstacles_by_distance(depth_data, obstacle_distance=1.0):
    """Distance-based obstacle detection"""
    obstacle_mask = np.zeros(depth_data.shape, dtype=np.uint8)
    valid_pixels = (depth_data > 0) & (depth_data < obstacle_distance)
    obstacle_mask[valid_pixels] = 255
    return obstacle_mask

# Calculate occupied range
def smooth_contours_ema(contours, min_area=2000):
    """
    Apply EMA smoothing to contours to reduce jitter
    Returns smoothed contour data with original convex hull shapes
    """
    global previous_contours, ema_alpha
    
    smoothed_contours = []
    current_contour_id = 0
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        
        # Get convex hull first
        hull = cv2.convexHull(cnt)
        
        # Get bounding box for matching
        x, y, w, h = cv2.boundingRect(hull)
        centroid_x = x + w // 2
        centroid_y = y + h // 2
        
        # Find best matching previous contour (simple distance-based matching)
        best_match_id = None
        min_distance = float('inf')
        
        for prev_id, prev_data in previous_contours.items():
            prev_x, prev_y = prev_data['centroid']
            distance = np.sqrt((centroid_x - prev_x)**2 + (centroid_y - prev_y)**2)
            
            # If contour is close enough to previous one, consider it a match
            if distance < 100 and distance < min_distance:  # 100 pixel threshold
                min_distance = distance
                best_match_id = prev_id
        
        # Apply EMA smoothing
        if best_match_id is not None:
            # Smooth with previous contour points
            prev_data = previous_contours[best_match_id]
            prev_hull = prev_data['hull']
            
            # EMA smoothing for hull points
            # Find the closest point in previous hull for each current hull point
            smoothed_hull_points = []
            
            for point in hull:
                px, py = point[0]
                
                # Find closest point in previous hull
                min_dist = float('inf')
                closest_prev_point = prev_hull[0][0]
                
                for prev_point in prev_hull:
                    ppx, ppy = prev_point[0]
                    dist = (px - ppx)**2 + (py - ppy)**2
                    if dist < min_dist:
                        min_dist = dist
                        closest_prev_point = [ppx, ppy]
                
                # Apply EMA smoothing
                smooth_x = int(ema_alpha * px + (1 - ema_alpha) * closest_prev_point[0])
                smooth_y = int(ema_alpha * py + (1 - ema_alpha) * closest_prev_point[1])
                
                smoothed_hull_points.append([[smooth_x, smooth_y]])
            
            # Convert back to numpy array
            smoothed_hull = np.array(smoothed_hull_points, dtype=np.int32)
            
            # Remove the matched previous contour
            del previous_contours[best_match_id]
            
        else:
            # New contour - no smoothing needed
            smoothed_hull = hull
        
        smoothed_contours.append(smoothed_hull)
        
        # Store current hull data for next frame
        previous_contours[current_contour_id] = {
            'hull': smoothed_hull,
            'centroid': (centroid_x, centroid_y),
            'area': area
        }
        current_contour_id += 1
    
    # Clean up old contours that weren't matched (expired)
    temp_contours = {}
    for i in range(current_contour_id):
        if i in previous_contours:
            temp_contours[i] = previous_contours[i]
    previous_contours = temp_contours
    
    return smoothed_contours

def add_obstacle_contours_smoothed(frame, mask_frame, min_area=2000):
    """Modified version with EMA smoothing - returns smoothed hulls directly"""
    contours, _ = cv2.findContours(mask_frame, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Apply EMA smoothing to contours (returns smoothed hulls)
    smoothed_hulls = smooth_contours_ema(contours, min_area)

        # Create a black and white mask for the smoothed hulls
    hull_mask = np.zeros((frame.shape[0], frame.shape[1]), dtype=np.uint8)
    
    occupied_ranges = []
    
    for hull in smoothed_hulls:
        area = cv2.contourArea(hull)
        if area > 1000:
            # Draw the smoothed hull directly
            cv2.drawContours(frame, [hull], -1, (0, 255, 0), 2)
            
            cv2.fillPoly(hull_mask, [hull], 255)

    return frame, hull_mask

def find_adaptive_navigation_line(contour_mask, depth_data, direction_to_target=None, navigation_mode="no_target_fallback", num_segments=15, min_width=50, min_segments_ratio=0.8):
    """
    Adaptive navigation line - always central line of chosen blank space, but space selection is biased toward target
    """
    h, w = contour_mask.shape
    
    # Check obstacle coverage
    total_pixels = h * w
    obstacle_pixels = np.count_nonzero(contour_mask)
    obstacle_coverage = obstacle_pixels / total_pixels
    
    if obstacle_coverage > 0.7:
        return []
    
    mid_height = h // 2
    navigation_points = []
    frame_center_x = w // 2
    
    for segment in range(num_segments):
        y_progress = segment / (num_segments - 1)
        y_center = int(h - y_progress * mid_height)
        y_center = max(mid_height, min(h - 1, y_center))
        
        free_space_line = contour_mask[y_center, :] == 0
        
        if not np.any(free_space_line):
            continue
        
        # Find continuous free space segments
        free_indices = np.where(free_space_line)[0]
        segments = []
        
        if len(free_indices) > 0:
            current_segment = [free_indices[0]]
            
            for i in range(1, len(free_indices)):
                if free_indices[i] == free_indices[i-1] + 1:
                    current_segment.append(free_indices[i])
                else:
                    segments.append(current_segment)
                    current_segment = [free_indices[i]]
            segments.append(current_segment)
            
            valid_segments = [seg for seg in segments if len(seg) >= min_width]
            
            if not valid_segments:
                continue
            
            # CHOOSE SEGMENT based on navigation mode (this is where bias happens)
            if navigation_mode in ["target_present", "target_tracking"] and direction_to_target is not None:
                # MODE 1 & 2: Choose segment closest to target direction
                target_pixel_bias = (direction_to_target / (camera_fov_horizontal / 2)) * frame_center_x
                preferred_x = frame_center_x + target_pixel_bias
                preferred_x = max(0, min(w-1, int(preferred_x)))
                
                # Find segment closest to target direction
                best_segment = None
                min_distance_to_target = float('inf')
                
                for seg in valid_segments:
                    seg_center = int(np.mean(seg))
                    distance_to_target = abs(seg_center - preferred_x)
                    
                    if distance_to_target < min_distance_to_target:
                        min_distance_to_target = distance_to_target
                        best_segment = seg
                
                chosen_segment = best_segment
                    
            else:
                # MODE 3: No target - choose widest space (safest path)
                chosen_segment = max(valid_segments, key=len)
            
            # ALWAYS use center of chosen segment (this ensures central line)
            best_x = int(np.mean(chosen_segment))  # Always center of the chosen segment
            
            point_depth = depth_data[y_center, best_x] if depth_data[y_center, best_x] > 0 else 1.0
            navigation_points.append((best_x, y_center, point_depth))
    
    # Check minimum segments requirement
    min_required_segments = int(num_segments * min_segments_ratio)
    if len(navigation_points) < min_required_segments:
        return []
    
    # Apply smoothing
    if len(navigation_points) >= 3:
        smoothed_points = []
        for i in range(len(navigation_points)):
            if i == 0 or i == len(navigation_points) - 1:
                smoothed_points.append(navigation_points[i])
            else:
                prev_x, prev_y, prev_depth = navigation_points[i-1]
                curr_x, curr_y, curr_depth = navigation_points[i]
                next_x, next_y, next_depth = navigation_points[i+1]
                
                smooth_x = int(0.3 * prev_x + 0.4 * curr_x + 0.3 * next_x)
                smooth_depth = 0.3 * prev_depth + 0.4 * curr_depth + 0.3 * next_depth
                
                smoothed_points.append((smooth_x, curr_y, smooth_depth))
        
        navigation_points = smoothed_points
    
    return navigation_points

def draw_navigation_line(image, navigation_points):
    """Draw simple yellow navigation line with temporal stability"""
    global previous_navigation_points, temporal_alpha
    
    if len(navigation_points) < 2:
        return image
    
    result = image.copy()
    
    # Apply temporal smoothing between frames
    if len(previous_navigation_points) == len(navigation_points):
        stabilized_points = []
        for i, (curr_point, prev_point) in enumerate(zip(navigation_points, previous_navigation_points)):
            curr_x, curr_y, curr_depth = curr_point
            prev_x, prev_y, prev_depth = prev_point
            
            # Smooth x coordinates for stability
            stable_x = int(temporal_alpha * curr_x + (1 - temporal_alpha) * prev_x)
            stable_depth = temporal_alpha * curr_depth + (1 - temporal_alpha) * prev_depth
            
            stabilized_points.append((stable_x, curr_y, stable_depth))
        
        navigation_points = stabilized_points
    
    # Store current points for next frame
    previous_navigation_points = navigation_points.copy()
    
    # Draw simple yellow line with consistent thickness
    line_thickness = 4
    yellow_color = (0, 255, 255)  # BGR format - yellow
    
    for i in range(len(navigation_points) - 1):
        x1, y1, _ = navigation_points[i]
        x2, y2, _ = navigation_points[i + 1]
        
        cv2.line(result, (x1, y1), (x2, y2), yellow_color, line_thickness)
    
    # Draw points for better visibility
    for x, y, _ in navigation_points:
        cv2.circle(result, (x, y), 3, yellow_color, -1)
    
    return result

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
            
            # Run TPU inference
            run_inference(interpreter, frame.tobytes())
            objs = get_objects(interpreter, THRESHOLD)[:TOP_K]
            
            # Process detections5
            detections = []
            for obj in objs:
                label = coco_labels.get(obj.id, f'id_{obj.id}')
                
                if label == TARGET_OBJECT:
                    # Scale bbox from model size back to camera size
                    bbox = obj.bbox
                    x0 = int(bbox.xmin * PROCESS_WIDTH / inference_size[0])
                    y0 = int(bbox.ymin * PROCESS_HEIGHT / inference_size[1])
                    x1 = int(bbox.xmax * PROCESS_WIDTH / inference_size[0])
                    y1 = int(bbox.ymax * PROCESS_HEIGHT / inference_size[1])
                    
                    # Clamp to frame bounds
                    x0 = max(0, min(x0, PROCESS_WIDTH - 1))
                    y0 = max(0, min(y0, PROCESS_HEIGHT - 1))
                    x1 = max(0, min(x1, PROCESS_WIDTH - 1))
                    y1 = max(0, min(y1, PROCESS_HEIGHT - 1))
                    
                    detections.append({
                        'bbox': (x0, y0, x1, y1),
                        'confidence': obj.score,
                        'label': label
                    })

            # Apply smart tracking to get the specific target object
            tracked_bbox = smart_object_tracking(frame, detections)
            
            # Create final detection list with only tracked object (if any)
            final_detections = []
            if tracked_bbox:
                final_detections.append({
                    'bbox': tracked_bbox,
                    'confidence': 0.95,
                    'label': TARGET_OBJECT
                })
            
            # Send results back to main thread (non-blocking)
            try:
                detection_results.put(final_detections, block=False)
            except queue.Full:
                # Remove old result and add new one
                try:
                    detection_results.get_nowait()
                except queue.Empty:
                    pass
                detection_results.put(final_detections, block=False)
                
        except queue.Empty:
            continue
        except Exception as e:
            print(f"Detection error: {e}")

def main():

    # Add frame counter for temporal consistency
    frame_count = 0
    
    # Configure RealSense pipeline
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, DEPTH_WIDTH, DEPTH_HEIGHT, rs.format.z16, FPS)
    config.enable_stream(rs.stream.color, COLOR_WIDTH, COLOR_HEIGHT, rs.format.bgr8, FPS)

    # Start streaming
    profile = pipeline.start(config)

    # Start detection thread
    detection_thread_handle = threading.Thread(target=detection_thread, daemon=True)
    detection_thread_handle.start()

    # Latest detection results
    current_detections = []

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

    print(f"Looking for: {TARGET_OBJECT}")
    print("Press 'q' to quit")

    try:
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
                depth_tolerance=0.018   # 1.3cm tolerance for vertical surfaces
            )

            # Send frame to detection thread (non-blocking)
            try:
                frame_queue.put(color_resized.copy(), block=False)
            except queue.Full:
                # Skip if queue full - keep camera smooth
                pass
            
            # Get latest detection results (non-blocking)
            try:
                current_detections = detection_results.get_nowait()
            except queue.Empty:
                # Keep using previous detections
                pass

            has_detection, direction_to_target, navigation_mode, status_message = process_detection_and_yaw_with_360(current_detections, PROCESS_WIDTH)

            for detection in current_detections:
                x0, y0, x1, y1 = detection['bbox']
                confidence = detection['confidence']
                
                # Draw green rectangle
                cv2.rectangle(color_resized, (x0, y0), (x1, y1), (0, 0, 255), 2)
                
                # Draw confidence
                text = f"{confidence:.2f}"
                cv2.putText(color_resized, text, (x0, y0 - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # Now you have:
            print(f"Mode: {navigation_mode} | {status_message}")
            
            frame_count += 1
            # Apply additional depth smoothing every few frames
            if frame_count % 1 == 0:  # Every 3rd frame
                frame_count = 0
            
                # DISTANCE-BASED obstacle detection
                distance_obstacles = detect_obstacles_by_distance(depth_resized, obstacle_distance=1.0)
                
                # COMBINE both methods
                combined_mask = cv2.bitwise_or(vertical_obstacles, distance_obstacles)
                
                # Add obstacle contours to RGB frame
                frame_with_contours, smoothed_hulls = add_obstacle_contours_smoothed(color_resized, combined_mask, 2000)

                # Find navigation line through free space
                navigation_points = find_adaptive_navigation_line(smoothed_hulls, depth_resized, direction_to_target, navigation_mode, min_width=75)

                # Draw navigation line on frame
                frame_with_navigation = draw_navigation_line(frame_with_contours, navigation_points)
                
                height, width, _ = frame_with_navigation.shape

                if show_preview:
                    cv2.imshow('Intel RealSense D435 Object Tracking', frame_with_navigation)
                
##                    # Optional: Show depth visualization
##                    colorizer = rs.colorizer()
##                    colorized_depth = np.asanyarray(colorizer.colorize(depth_frame_filtered).get_data())
##                    cv2.imshow('Depth', colorized_depth)
##                    
####                    # Optional: Show obstacle mask
####                    cv2.imshow('Obstacles', combined_mask)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):  # Reset tracking
                print("Reset - ready for new voice command")
                target_yaw = None
                target_ever_seen = False  # Reset target history
                target_completely_lost = False
                total_rotation = 0.0
                last_yaw_for_360 = None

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
