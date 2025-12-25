import cv2
import numpy as np
import time
from mpu9250 import MPU9250
from multiprocessing import shared_memory
from pycoral.adapters.common import input_size
from pycoral.adapters.detect import get_objects
from pycoral.utils.dataset import read_label_file
from pycoral.utils.edgetpu import make_interpreter, run_inference

# Configuration
MODEL_PATH = 'mobilenet_ssd_v2_coco_quant_postprocess_edgetpu.tflite'
LABEL_PATH = 'coco_labels.txt'
SHM_NAME = 'video_frame'
SHM_FRAME_SHAPE = (300, 300, 3)
TOP_K = 10
THRESHOLD = 0.3
TARGET_OBJECT = "chair"
HIST_THRESHOLD = 0.6
MAX_CENTROID_DIST = 100
CAMERA_FOV = 41.0
SMOOTHING_ALPHA = 0.1
ACC_SCALE = 0.001

class Track:
    def __init__(self, track_id, bbox, hist, label):
        self.id = track_id
        self.hist = hist
        self.label = label
        self.bbox = bbox
        self.centroid = self.get_centroid(bbox)
        self.kalman = self.init_kalman(self.centroid)
        self.age = 0
        self.missing = 0

    def init_kalman(self, centroid):
        kf = cv2.KalmanFilter(4, 2)
        kf.measurementMatrix = np.eye(2, 4, dtype=np.float32)
        kf.transitionMatrix = np.array([[1, 0, 1, 0],
                                        [0, 1, 0, 1],
                                        [0, 0, 1, 0],
                                        [0, 0, 0, 1]], dtype=np.float32)
        kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
        kf.statePre[:2, 0] = centroid
        return kf

    def get_centroid(self, bbox):
        x0, y0, x1, y1 = bbox
        return np.array([(x0 + x1) // 2, (y0 + y1) // 2], dtype=np.float32)

    def predict(self):
        prediction = self.kalman.predict()
        return int(prediction[0]), int(prediction[1])

    def update(self, bbox, hist, label):
        self.bbox = bbox
        self.hist = hist
        self.label = label
        self.centroid = self.get_centroid(bbox)
        self.kalman.correct(self.centroid.reshape(2, 1))
        self.missing = 0
        self.age += 1

    def mark_missing(self):
        self.missing += 1

# Utility functions
def extract_histogram(img, bbox):
    x0, y0, x1, y1 = bbox
    roi = img[y0:y1, x0:x1]
    if roi.size == 0:
        return None
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist

def compare_histograms(hist1, hist2):
    if hist1 is None or hist2 is None:
        return -1
    return cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)

def centroid_distance(c1, c2):
    return np.linalg.norm(np.array(c1) - np.array(c2))

def map_pixel_to_angle_centered(x_pixel, frame_width):
    relative_pos = (x_pixel - frame_width / 2) / (frame_width / 2)
    return (CAMERA_FOV / 2) * relative_pos

def compute_angle_to_object(user_pos, user_yaw, object_pos):
    dx = object_pos[0] - user_pos[0]
    dy = object_pos[1] - user_pos[1]
    world_angle = np.degrees(np.arctan2(dy, dx))
    rel_angle = world_angle - user_yaw
    if rel_angle > 180:
        rel_angle -= 360
    elif rel_angle < -180:
        rel_angle += 360
    return round(rel_angle, 1)

def draw_tracks(frame, tracks, angle_to_object):
    for t in tracks:
        x0, y0, x1, y1 = t.bbox
        label = f'ID {t.id} {t.label}'
        cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 0), 2)
        cx, cy = t.predict()
        cv2.putText(frame, label, (x0, y0 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)

    cv2.putText(frame, f"Object Angle: {angle_to_object:.1f}°", (10, 25),
                cv2.FONT_HERSHEY_PLAIN, 1.2, (0, 255, 255), 1)
    return frame

def draw_compass(frame, yaw, center=(50, 50), length=40):
    """Draw a compass arrow indicating the yaw direction."""
    angle_rad = np.radians(-yaw)  # negative to rotate clockwise
    end_x = int(center[0] + length * np.cos(angle_rad))
    end_y = int(center[1] + length * np.sin(angle_rad))

    cv2.arrowedLine(frame, center, (end_x, end_y), (0, 0, 255), 2, tipLength=0.3)
    cv2.putText(frame, "N", (center[0] - 10, center[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return frame

def main():
    print("Initializing IMU...")
    imu = MPU9250()

    interpreter = make_interpreter(MODEL_PATH)
    interpreter.allocate_tensors()
    labels = read_label_file(LABEL_PATH)
    inference_size = input_size(interpreter)

    shm = shared_memory.SharedMemory(name=SHM_NAME)
    frame_np = np.ndarray(SHM_FRAME_SHAPE, dtype=np.uint8, buffer=shm.buf)

    tracks = []
    next_id = 0
    max_missing = 10

    object_locked = False
    object_world_pos = None
    smoothed_yaw = 0
    user_pos = np.array([0.0, 0.0])
    last_time = time.time()

    try:
        while True:
            frame = frame_np.copy()
            current_time = time.time()
            dt = current_time - last_time
            last_time = current_time

            rgb_resized = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            run_inference(interpreter, rgb_resized.tobytes())

            objs = get_objects(interpreter, THRESHOLD)[:TOP_K]
            height, width, _ = frame.shape
            scale_x, scale_y = width / inference_size[0], height / inference_size[1]

            filtered_objs = [obj for obj in objs if labels.get(obj.id, '') == TARGET_OBJECT]
            detections = []

            for obj in filtered_objs:
                bbox = obj.bbox.scale(scale_x, scale_y)
                x0, y0, x1, y1 = int(bbox.xmin), int(bbox.ymin), int(bbox.xmax), int(bbox.ymax)
                hist = extract_histogram(frame, (x0, y0, x1, y1))
                centroid = np.array([(x0 + x1) // 2, (y0 + y1) // 2])
                label_name = labels.get(obj.id, 'object')
                detections.append(((x0, y0, x1, y1), hist, centroid, label_name))

            assigned = set()
            for bbox, hist, centroid, label in detections:
                best_id = None
                best_score = -1
                for t in tracks:
                    score = compare_histograms(hist, t.hist)
                    dist = centroid_distance(centroid, t.centroid)
                    if score > HIST_THRESHOLD and dist < MAX_CENTROID_DIST and score > best_score:
                        best_score = score
                        best_id = t

                if best_id is not None:
                    best_id.update(bbox, hist, label)
                    assigned.add(best_id.id)
                else:
                    tracks.append(Track(next_id, bbox, hist, label))
                    next_id += 1

            for t in tracks:
                if t.id not in assigned:
                    t.mark_missing()
            tracks = [t for t in tracks if t.missing < max_missing]

            # Get smoothed yaw
            angles = imu.get_angles()
            smoothed_yaw = (1 - SMOOTHING_ALPHA) * smoothed_yaw + SMOOTHING_ALPHA * angles['yaw']

            # Estimate user movement
            accel = imu.get_accelerometer_data()
            dx = accel['x'] * dt * ACC_SCALE
            dy = accel['y'] * dt * ACC_SCALE

            heading_rad = np.radians(smoothed_yaw)
            vx = dx * np.cos(heading_rad) - dy * np.sin(heading_rad)
            vy = dx * np.sin(heading_rad) + dy * np.cos(heading_rad)
            user_pos += np.array([vx, vy])

            # Lock object
            if not object_locked and tracks:
                target_track = min(tracks, key=lambda t: t.id)
                cx, _ = target_track.get_centroid(target_track.bbox)
                screen_angle = map_pixel_to_angle_centered(cx, width)
                obj_heading_rad = np.radians(smoothed_yaw + screen_angle)
                distance = 1.0  # assumed distance
                obj_x = user_pos[0] + distance * np.cos(obj_heading_rad)
                obj_y = user_pos[1] + distance * np.sin(obj_heading_rad)
                object_world_pos = (obj_x, obj_y)
                object_locked = True
                print(f"Locked object at global pos {object_world_pos}")

            # Compute object angle from current position
            if object_locked:
                angle_to_object = compute_angle_to_object(user_pos, smoothed_yaw, object_world_pos)
            else:
                angle_to_object = 0

            display_frame = draw_tracks(frame.copy(), tracks, angle_to_object)
            display_frame = draw_compass(display_frame, smoothed_yaw)
            cv2.imshow('Tracking + Navigation', display_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        cv2.destroyAllWindows()
        shm.close()

if __name__ == '__main__':
    main()
