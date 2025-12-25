import cv2
import pandas as pd
import numpy as np
from ultralytics import YOLO
import cvzone
from multiprocessing import shared_memory
import time
import math
from mpu9250 import MPU9250

def calculate_relative_position(box_coords, frame_shape):
    """Calculate relative position from bounding box"""
    x1, y1, x2, y2 = box_coords
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2
    
    # Convert to angles from center of frame
    fov_horizontal = 60  # Approximate FOV of camera in degrees
    fov_vertical = 45
    
    angle_x = ((center_x - frame_shape[1]/2) / (frame_shape[1]/2)) * (fov_horizontal/2)
    angle_y = ((center_y - frame_shape[0]/2) / (frame_shape[0]/2)) * (fov_vertical/2)
    
    # Estimate distance based on box size
    box_height = y2 - y1
    relative_distance = frame_shape[0] / box_height
    
    return {
        'angle_x': angle_x,
        'angle_y': angle_y,
        'distance': relative_distance
    }

class PositionTracker:
    def __init__(self, mpu):
        self.mpu = mpu
        self.is_tracking = False
        self.locked_position = None
        self.reference_angles = None
        self.locked_class_id = None
    
    def start_tracking(self, class_id, box_coords, frame_shape):
        self.is_tracking = True
        self.locked_class_id = class_id
        self.locked_position = calculate_relative_position(box_coords, frame_shape)
        self.reference_angles = self.mpu.get_angles()
        print(f"Started tracking object. Reference angles: {self.reference_angles}")
    
    def stop_tracking(self):
        self.is_tracking = False
        self.locked_position = None
        self.reference_angles = None
        self.locked_class_id = None
        print("Stopped tracking")
    
    def get_direction_to_target(self):
        if not self.is_tracking or not self.reference_angles:
            return None
        
        current_angles = self.mpu.get_angles()
        
        # Calculate angle differences
        yaw_diff = current_angles['yaw'] - self.reference_angles['yaw']
        pitch_diff = current_angles['pitch'] - self.reference_angles['pitch']
        roll_diff = current_angles['roll'] - self.reference_angles['roll']
        
        # Normalize yaw difference to -180 to 180
        if yaw_diff > 180:
            yaw_diff -= 360
        elif yaw_diff < -180:
            yaw_diff += 360
        
        return {
            'yaw_difference': yaw_diff,
            'pitch_difference': pitch_diff,
            'roll_difference': roll_diff,
            'current_angles': current_angles
        }


def main():
    # Initialize YOLO model
    model = YOLO('240_yolov8n_full_integer_quant_edgetpu.tflite')
    
    # Read class names
    with open("yolo8n_coco.txt", "r") as my_file:
        class_list = my_file.read().split("\n")
    
    # Initialize MPU9250
    try:
        mpu = MPU9250()
        print("MPU9250 initialized successfully")
    except Exception as e:
        print(f"Error initializing MPU9250: {e}")
        return
    
    # Initialize position tracker
    tracker = PositionTracker(mpu)
    
    # Shared memory setup
    frame_shape = (240, 240, 3)
    frame_size = np.prod(frame_shape) * np.dtype(np.uint8).itemsize
    
    # Wait for shared memory
    while True:
        try:
            shm = shared_memory.SharedMemory(name="video_frame")
            print("Connected to shared memory.")
            break
        except FileNotFoundError:
            print("Waiting for shared memory to be created...")
            time.sleep(1)
    
    try:
        while True:
            # Read frame from shared memory
            frame = np.frombuffer(shm.buf[:frame_size], dtype=np.uint8).reshape(frame_shape)
            
            # Run YOLO detection
            results = model.predict(frame, imgsz=240)
            detections = results[0].boxes.data
            detections_df = pd.DataFrame(detections).astype("float")
            
            # Process detections
            for index, row in detections_df.iterrows():
                confidence = row[4] * 100
                if confidence > 50:
                    x1, y1, x2, y2 = int(row[0]), int(row[1]), int(row[2]), int(row[3])
                    class_id = int(row[5])
                    class_name = class_list[class_id]
                    
                    # If not tracking and detect a chair, start tracking first chair
                    if not tracker.is_tracking and class_name == 'chair':
                        tracker.start_tracking(class_id, (x1, y1, x2, y2), frame_shape)
                    
                    # Draw detection box
                    color = (0, 255, 0) if tracker.is_tracking and class_id == tracker.locked_class_id else (255, 0, 0)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cvzone.putTextRect(frame, f'{class_name} {int(confidence)}%', (x1, y1), 1, 1)

            # If tracking, show direction information
            if tracker.is_tracking:
                direction = tracker.get_direction_to_target()
                if direction:
                    # Get current angles from MPU9250
                    current = direction['current_angles']
                    differences = {
                        'yaw': direction['yaw_difference'],
                        'pitch': direction['pitch_difference'],
                        'roll': direction['roll_difference']
                    }
                    
                    # Display angles and differences
                    y_pos = 30
                    for angle_type, value in current.items():
                        cvzone.putTextRect(frame, f"Current {angle_type}: {value:.1f}", 
                                         (10, y_pos), 1, 1)
                        y_pos += 30
                    
                    # Show required movements
                    if abs(differences['yaw']) > 5:
                        direction_text = "RIGHT" if differences['yaw'] < 0 else "LEFT"
                        cvzone.putTextRect(frame, f"Turn {direction_text}: {abs(differences['yaw']):.1f}", 
                                         (10, y_pos), 1, 1)
                        y_pos += 30
                    
                    if abs(differences['pitch']) > 5:
                        direction_text = "DOWN" if differences['pitch'] < 0 else "UP"
                        cvzone.putTextRect(frame, f"Look {direction_text}: {abs(differences['pitch']):.1f}", 
                                         (10, y_pos), 1, 1)
            
            # Display frame
            resize_frame = cv2.resize(frame, (480, 360), interpolation=cv2.INTER_NEAREST)
            cv2.imshow("YOLO Detection", resize_frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                break
            elif key == ord('d'):  # 'd' key
                if tracker.is_tracking:
                    tracker.stop_tracking()
                    print("Tracking disabled")
    
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        shm.close()

if __name__ == "__main__":
    main()
