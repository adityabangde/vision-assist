import cv2
import numpy as np
import ArducamDepthCamera as ac
import smbus
import time
import math
import threading

confidence_value = 30

class MPU9250:
    def __init__(self, address=0x68):
        self.address = address
        self.bus = smbus.SMBus(1)
        self.bus.write_byte_data(self.address, 0x6B, 0x00)
        self.bus.write_byte_data(self.address, 0x1B, 0x00)
        self.last_read_time = time.time()
        self.last_z_angle = 0.0
        self.gyro_offset_z = 0.0
        print("Calibrating gyroscope...")
        self.calibrate_gyro()
        print("Calibration complete!")

    def read_raw_data(self, addr):
        high = self.bus.read_byte_data(self.address, addr)
        low = self.bus.read_byte_data(self.address, addr + 1)
        value = (high << 8) | low
        if value > 32767:
            value -= 65536
        return value

    def calibrate_gyro(self, num_readings=100):
        z_sum = 0
        for _ in range(num_readings):
            z = self.read_raw_data(0x47) * 0.007629394531250
            z_sum += z
        self.gyro_offset_z = z_sum / num_readings

    def get_yaw(self):
        gyro_z = self.read_raw_data(0x47) * 0.007629394531250 - self.gyro_offset_z
        current_time = time.time()
        dt = current_time - self.last_read_time
        self.last_read_time = current_time
        self.last_z_angle += gyro_z * dt
        if self.last_z_angle > 180:
            self.last_z_angle -= 360
        elif self.last_z_angle < -180:
            self.last_z_angle += 360
        return round(self.last_z_angle, 1)

class SLAMMapper:
    def __init__(self, map_size=400):
        self.map_size = map_size
        self.center = map_size // 2
        self.camera_x = self.center
        self.camera_y = self.center
        
        # Point storage with cleanup threshold
        self.map_points = []
        self.cleanup_threshold = 3  # pixels - merge points closer than this
        self.cleanup_counter = 0
        
        # Create background
        self.base_image = np.ones((map_size, map_size, 3), dtype=np.uint8) * 255
        self.draw_grid()
        
        # Threading lock for point list
        self.points_lock = threading.Lock()
        
        print("SLAM Ready - Press 'q' to quit")

    def draw_grid(self):
        grid_spacing = 50
        grid_color = (220, 220, 220)
        for x in range(0, self.map_size, grid_spacing):
            cv2.line(self.base_image, (x, 0), (x, self.map_size), grid_color, 1)
        for y in range(0, self.map_size, grid_spacing):
            cv2.line(self.base_image, (0, y), (self.map_size, y), grid_color, 1)

    def cleanup_points(self):
        """Remove duplicate/close points to keep clean boundaries"""
        with self.points_lock:
            if len(self.map_points) < 2:
                return
            
            cleaned_points = []
            for i, (x1, y1, d1) in enumerate(self.map_points):
                keep_point = True
                for j, (x2, y2, d2) in enumerate(cleaned_points):
                    distance = math.sqrt((x1 - x2)**2 + (y1 - y2)**2)
                    if distance < self.cleanup_threshold:
                        # Keep the closer measurement
                        if d1 < d2:
                            cleaned_points[j] = (x1, y1, d1)
                        keep_point = False
                        break
                
                if keep_point:
                    cleaned_points.append((x1, y1, d1))
            
            removed_count = len(self.map_points) - len(cleaned_points)
            self.map_points = cleaned_points
            if removed_count > 0:
                print(f"Cleaned {removed_count} duplicate points")

    def add_measurement(self, yaw_angle, distance_cm):
        if distance_cm > 200 or distance_cm < 5:
            return
            
        yaw_rad = math.radians(yaw_angle)
        point_x = self.camera_x + distance_cm * math.sin(yaw_rad)
        point_y = self.camera_y - distance_cm * math.cos(yaw_rad)
        
        point_x = int(round(point_x))
        point_y = int(round(point_y))
        
        if 0 <= point_x < self.map_size and 0 <= point_y < self.map_size:
            with self.points_lock:
                self.map_points.append((point_x, point_y, distance_cm))
            
            # Cleanup every 50 points
            self.cleanup_counter += 1
            if self.cleanup_counter >= 50:
                self.cleanup_points()
                self.cleanup_counter = 0

    def draw_arrow(self, image, center_x, center_y, yaw_angle, size=15):
        """Draw arrow pointing in yaw direction"""
        yaw_rad = math.radians(yaw_angle)
        
        # Arrow tip
        tip_x = int(center_x + size * math.sin(yaw_rad))
        tip_y = int(center_y - size * math.cos(yaw_rad))
        
        # Arrow base corners
        base_angle1 = yaw_rad + math.radians(150)
        base_angle2 = yaw_rad - math.radians(150)
        base_size = size * 0.6
        
        base1_x = int(center_x + base_size * math.sin(base_angle1))
        base1_y = int(center_y - base_size * math.cos(base_angle1))
        base2_x = int(center_x + base_size * math.sin(base_angle2))
        base2_y = int(center_y - base_size * math.cos(base_angle2))
        
        # Draw arrow
        arrow_points = np.array([[tip_x, tip_y], [base1_x, base1_y], [base2_x, base2_y]], np.int32)
        cv2.fillPoly(image, [arrow_points], (255, 0, 0))  # Blue arrow
        cv2.polylines(image, [arrow_points], True, (200, 0, 0), 2)

    def update_visualization(self, current_yaw):
        display_image = self.base_image.copy()
        
        # Draw all points
        with self.points_lock:
            for point_x, point_y, _ in self.map_points:
                cv2.circle(display_image, (point_x, point_y), 2, (0, 0, 255), -1)
        
        # Draw camera with directional arrow
        cv2.circle(display_image, (self.camera_x, self.camera_y), 8, (255, 0, 0), -1)
        self.draw_arrow(display_image, self.camera_x, self.camera_y, current_yaw)
        
        # Info text
        with self.points_lock:
            point_count = len(self.map_points)
        cv2.putText(display_image, f'Points: {point_count} | Yaw: {current_yaw:.1f}°', 
                   (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        
        cv2.imshow('SLAM Mapping', display_image)
        return cv2.waitKey(1) & 0xFF

    def save_map(self, filename='slam_map.png'):
        display_image = self.base_image.copy()
        with self.points_lock:
            for point_x, point_y, _ in self.map_points:
                cv2.circle(display_image, (point_x, point_y), 2, (0, 0, 255), -1)
        cv2.circle(display_image, (self.camera_x, self.camera_y), 8, (255, 0, 0), -1)
        cv2.imwrite(filename, display_image)
        print(f"Map saved as {filename}")

def main():
    print("SLAM System Starting...")
    
    mpu = MPU9250()
    mapper = SLAMMapper()
    
    cam = ac.ArducamCamera()
    ret = cam.open(ac.Connection.CSI, 8)
    if ret != 0:
        print("Failed to open camera. Error code:", ret)
        return

    ret = cam.start(ac.FrameType.DEPTH)
    if ret != 0:
        print("Failed to start camera. Error code:", ret)
        cam.close()
        return

    print("SLAM system ready!")
    
    try:
        while True:
            current_yaw = mpu.get_yaw()
            
            frame = cam.requestFrame(10)
            if frame is not None and isinstance(frame, ac.DepthData):
                depth_buf = frame.depth_data
                confidence_buf = frame.confidence_data

                depth_buf = cv2.rotate(depth_buf, cv2.ROTATE_180)
                confidence_buf = cv2.rotate(confidence_buf, cv2.ROTATE_180)
                depth_buf[confidence_buf < confidence_value] = 4000

                height, width = depth_buf.shape
                center_y, center_x = height // 2, width // 2
                center_depth_cm = depth_buf[center_y, center_x] / 10

                if center_depth_cm < 200:
                    mapper.add_measurement(current_yaw, center_depth_cm)
                
                cam.releaseFrame(frame)
                
                key = mapper.update_visualization(current_yaw)
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    mapper.save_map()
            
    except KeyboardInterrupt:
        print("\nStopping SLAM system...")
        mapper.save_map()
        with mapper.points_lock:
            print(f"Total mapped points: {len(mapper.map_points)}")
    
    finally:
        cam.stop()
        cam.close()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
