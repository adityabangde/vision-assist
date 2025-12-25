import cv2
import numpy as np
import time
from picamera2 import Picamera2
import ArducamDepthCamera as ac

# ---------- Setup ----------

# PiCamera (OV5647) Initialization
picam2 = Picamera2()
full_res = picam2.sensor_modes[0]["size"]
config = picam2.create_video_configuration(
    main={"size": full_res, "format": "RGB888"}
)
picam2.configure(config)
picam2.start()
time.sleep(1)

# Arducam ToF Initialization
cam = ac.ArducamCamera()
if cam.open(ac.Connection.CSI, 8) != 0:
    print("Failed to open Arducam")
    exit()
if cam.start(ac.FrameType.DEPTH) != 0:
    print("Failed to start Arducam")
    cam.close()
    exit()
depth_range = cam.getControl(ac.Control.RANGE)

# ---------- Parameters ----------
CAMERA_RES = (180, 240)
ROTATE_FRAMES = True
OVERLAY_ALPHA = 0.5
CONFIDENCE_THRESHOLD = 20

# ---------- Utility Functions ----------

def preprocess_tof(depth_buf, confidence_buf, range_val, threshold=20):
    depth_buf = np.nan_to_num(depth_buf)
    confidence_buf = np.nan_to_num(confidence_buf)
    depth_buf[confidence_buf < threshold] = 0
    result = (depth_buf * (255.0 / range_val)).astype(np.uint8)
    result_color = cv2.applyColorMap(result, cv2.COLORMAP_JET)
    return result_color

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

# ---------- Create GUI for Live Adjustment ----------
cv2.namedWindow("Overlay View")
cv2.createTrackbar("Shift X", "Overlay View", 70, 100, lambda x: None)
cv2.createTrackbar("Shift Y", "Overlay View", 70, 100, lambda x: None)

# ---------- Main Loop ----------
try:
    while True:
        # Capture from PiCamera
        picam_frame = picam2.capture_array()
        picam_frame = cv2.resize(picam_frame, CAMERA_RES)
        if ROTATE_FRAMES:
            picam_frame = cv2.rotate(picam_frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

        # Capture from Arducam ToF
        frame = cam.requestFrame(2000)
        if frame and isinstance(frame, ac.DepthData):
            depth = frame.depth_data
            conf = frame.confidence_data
            cam.releaseFrame(frame)

            tof_frame = preprocess_tof(depth, conf, depth_range)
            tof_frame = cv2.resize(tof_frame, CAMERA_RES)
            if ROTATE_FRAMES:
                tof_frame = cv2.rotate(tof_frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

            # Get shift values from sliders
            shift_x = cv2.getTrackbarPos("Shift X", "Overlay View") - 50
            shift_y = cv2.getTrackbarPos("Shift Y", "Overlay View") - 50
            tof_frame = shift_image(tof_frame, shift_x, shift_y)

            # Match shape and channels
            picam_frame, tof_frame = ensure_same_shape(picam_frame, tof_frame)

            # Overlay and display
            overlay = cv2.addWeighted(picam_frame, 1 - OVERLAY_ALPHA, tof_frame, OVERLAY_ALPHA, 0)
            cv2.imshow("PiCamera", picam_frame)
            cv2.imshow("ToF Camera", tof_frame)
            cv2.imshow("Overlay View", overlay)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    print("Stopped by user.")

finally:
    cam.stop()
    cam.close()
    cv2.destroyAllWindows()
