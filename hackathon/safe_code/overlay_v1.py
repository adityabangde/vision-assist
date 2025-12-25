import cv2
import numpy as np
from multiprocessing import shared_memory

# ---------- Parameters ----------
CAMERA_RES = (240, 180)
OVERLAY_ALPHA = 0.5

# Fixed shift values
SHIFT_X = 42 - 50  # -8
SHIFT_Y = 36 - 50  # -14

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

# Connect to shared memory
try:
    shm_picam = shared_memory.SharedMemory(name="picam_frame")
    shm_tof = shared_memory.SharedMemory(name="tof_frame")
except FileNotFoundError:
    print("Shared memory not found. Run transmitter first.")
    exit()

# ---------- Main Loop ----------
try:
    while True:
        # Get frames from shared memory
        picam_frame = np.frombuffer(shm_picam.buf, dtype=np.uint8).reshape(CAMERA_RES[1], CAMERA_RES[0], 3)
        tof_frame = np.frombuffer(shm_tof.buf, dtype=np.uint8).reshape(CAMERA_RES[1], CAMERA_RES[0], 3)
        
        # Apply fixed shift values
        tof_frame = shift_image(tof_frame, SHIFT_X, SHIFT_Y)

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
    shm_picam.close()
    shm_tof.close()
    cv2.destroyAllWindows()
