import cv2
import numpy as np
import time
from picamera2 import Picamera2
import ArducamDepthCamera as ac
from multiprocessing import shared_memory

# Parameters
CAMERA_RES = (240, 180)
ROTATE_FRAMES = True
CONFIDENCE_THRESHOLD = 20
frame_size = CAMERA_RES[1] * CAMERA_RES[0] * 3
depth_size = CAMERA_RES[1] * CAMERA_RES[0] * 2  # 16-bit depth data
confidence_size = CAMERA_RES[1] * CAMERA_RES[0]  # 8-bit confidence data

def preprocess_tof(depth_buf, confidence_buf, range_val, threshold=20):
    depth_buf = np.nan_to_num(depth_buf)
    confidence_buf = np.nan_to_num(confidence_buf)
    depth_buf[confidence_buf < threshold] = 0
    result = (depth_buf * (255.0 / range_val)).astype(np.uint8)
    result_color = cv2.applyColorMap(result, cv2.COLORMAP_JET)
    return result_color

# Initialize PiCamera (OV5647)
picam2 = Picamera2()
full_res = picam2.sensor_modes[0]["size"]
config = picam2.create_video_configuration(
    main={"size": full_res, "format": "RGB888"}
)
picam2.configure(config)
picam2.start()
time.sleep(1)

# Initialize Arducam ToF
cam = ac.ArducamCamera()
if cam.open(ac.Connection.CSI, 8) != 0:
    print("Failed to open Arducam")
    exit()
if cam.start(ac.FrameType.DEPTH) != 0:
    print("Failed to start Arducam")
    cam.close()
    exit()
depth_range = cam.getControl(ac.Control.RANGE)

# Create shared memory
shm_picam = shared_memory.SharedMemory(create=True, size=frame_size, name="picam_frame")
shm_tof_rgb = shared_memory.SharedMemory(create=True, size=frame_size, name="tof_rgb_frame")
shm_tof_depth = shared_memory.SharedMemory(create=True, size=depth_size, name="tof_depth_frame")
shm_tof_confidence = shared_memory.SharedMemory(create=True, size=confidence_size, name="tof_confidence_frame")

try:
    while True:
        # Capture from PiCamera
        picam_frame = picam2.capture_array()
        picam_frame = cv2.resize(picam_frame, CAMERA_RES)
        if ROTATE_FRAMES:
            picam_frame = cv2.rotate(picam_frame, cv2.ROTATE_180)
        
        # Send to shared memory
        shm_picam.buf[:frame_size] = picam_frame.tobytes()

        # Capture from Arducam ToF
        frame = cam.requestFrame(2000)
        if frame and isinstance(frame, ac.DepthData):
            depth = frame.depth_data
            conf = frame.confidence_data
            cam.releaseFrame(frame)

            # Rotate both depth and confidence data by 180 degrees
##            depth = cv2.rotate(depth, cv2.ROTATE_180)
##            conf = cv2.rotate(conf, cv2.ROTATE_180)

            # Apply median filter to reduce noise on depth
            depth_filtered = cv2.medianBlur(depth, 5)

            # Process RGB colorized depth
            tof_rgb_frame = preprocess_tof(depth_filtered, conf, depth_range)
            tof_rgb_frame = cv2.resize(tof_rgb_frame, CAMERA_RES)
            if ROTATE_FRAMES:
                tof_rgb_frame = cv2.rotate(tof_rgb_frame, cv2.ROTATE_180)
            
            # Process raw depth data
            depth_resized = cv2.resize(depth_filtered.astype(np.uint16), CAMERA_RES)
            if ROTATE_FRAMES:
                depth_resized = cv2.rotate(depth_resized, cv2.ROTATE_180)
            
            # Process confidence data
            conf_resized = cv2.resize(conf.astype(np.uint8), CAMERA_RES)
            if ROTATE_FRAMES:
                conf_resized = cv2.rotate(conf_resized, cv2.ROTATE_180)
            
            # Send to shared memory
            shm_tof_rgb.buf[:frame_size] = tof_rgb_frame.tobytes()
            shm_tof_depth.buf[:depth_size] = depth_resized.tobytes()
            shm_tof_confidence.buf[:confidence_size] = conf_resized.tobytes()

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    print("Stopped by user.")

finally:
    picam2.stop()
    cam.stop()
    cam.close()
    shm_picam.close()
    shm_picam.unlink()
    shm_tof_rgb.close()
    shm_tof_rgb.unlink()
    shm_tof_depth.close()
    shm_tof_depth.unlink()
    shm_tof_confidence.close()
    shm_tof_confidence.unlink()
    cv2.destroyAllWindows()
 
