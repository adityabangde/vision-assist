import cv2
import numpy as np
import ArducamDepthCamera as ac
from multiprocessing import shared_memory
from picamera2 import Picamera2
import time

confidence_value = 20
max_depth_value = 900

# Shared memory objects
shm_mask = None
shm_depth = None
shm_rgb = None
shm_confidence = None


def getPreviewRGB(preview: np.ndarray, confidence: np.ndarray, depth: np.ndarray, max_depth=1500):
    preview = np.nan_to_num(preview)
    mask = confidence < confidence_value
    
    depth_mask = depth <= max_depth
    valid_mask = np.logical_and(mask, depth_mask)
    preview[mask] = 0
    
    return preview, mask, valid_mask


def on_confidence_changed(value):
    global confidence_value
    confidence_value = value


def classify_surface_by_slope(depth_data):
    h, w = depth_data.shape
    classification_mask = np.zeros((h, w), dtype=np.uint8)

    simplified_depth = (depth_data * 0.01).astype(np.uint8)

    window_size = 10
    step_size = 2

    invalid_4000 = depth_data == 4000
    invalid_zero = simplified_depth == 0

    for x in range(0, w, step_size):
        bump = False
        
        depth_col = depth_data[:, x]
        simplified_col = simplified_depth[:, x]
        invalid_4000_col = invalid_4000[:, x]
        invalid_zero_col = invalid_zero[:, x]
        
        for y in range(h - 1, window_size, -1):
            if invalid_4000_col[y - window_size] or invalid_4000_col[y] or invalid_zero_col[y - window_size] or invalid_zero_col[y]:
                continue

            top = int(simplified_col[y - window_size])
            bottom = int(simplified_col[y])

            slope = (bottom - top) / float(window_size)
            
            if slope >= 0.1 and not bump:
                bump = True
            elif slope < 0 and bump:
                bump = False                
            if bump:
                classification_mask[y, x] = 255
                if x + 1 < w:
                    classification_mask[y, x + 1] = 255

    return classification_mask


def main():
    global shm_mask, shm_depth, shm_rgb, shm_confidence
    
    print("Arducam Depth Camera Demo.")
    print("  SDK version:", ac.__version__)

    cam = ac.ArducamCamera()
    
    # Initialize RGB camera
    picam2 = Picamera2(camera_num=0)
    config = picam2.create_preview_configuration()
    picam2.configure(config)
    picam2.start()
    
    open_kernel = np.ones((2, 2), np.uint8)
    close_kernel = np.ones((3, 3), np.uint8)
    bridge_kernel = np.ones((7, 7), np.uint8)
    horizontal_kernel = np.ones((1, 5), np.uint8)
    
    final_mask = None

    ret = cam.open(ac.Connection.CSI, 8)
    if ret != 0:
        print("Failed to open camera. Error code:", ret)
        return

    ret = cam.start(ac.FrameType.DEPTH)
    if ret != 0:
        print("Failed to start camera. Error code:", ret)
        cam.close()
        return

    r = cam.getControl(ac.Control.RANGE)
    info = cam.getCameraInfo()
    print(f"Camera resolution: {info.width}x{info.height}")
    
    # Create shared memory for mask, depth, RGB and confidence data
    h, w = 180, 240
    mask_size = h * w * np.dtype(np.uint8).itemsize
    depth_size = h * w * np.dtype(np.uint16).itemsize
    rgb_size = 300 * 300 * 3 * np.dtype(np.uint8).itemsize
    confidence_size = h * w * np.dtype(np.uint8).itemsize
    
    try:
        shm_mask = shared_memory.SharedMemory(create=True, size=mask_size, name='obstacle_mask')
        shm_depth = shared_memory.SharedMemory(create=True, size=depth_size, name='filtered_depth')
        shm_rgb = shared_memory.SharedMemory(create=True, size=rgb_size, name='rgb_frame')
        shm_confidence = shared_memory.SharedMemory(create=True, size=confidence_size, name='confidence_data')
        print("Shared memory created: obstacle_mask, filtered_depth, rgb_frame, confidence_data")
    except Exception as e:
        print(f"Error creating shared memory: {e}")
        picam2.stop()
        cam.close()
        return

    if info.device_type == ac.DeviceType.VGA:
        cv2.createTrackbar("confidence", "preview", confidence_value, 255, on_confidence_changed)

    color_scale = 255.0 / r
    frame_count = 0

    try:
        while True:
            # Capture RGB frame
            rgb_frame = picam2.capture_array()
            rgb_frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
            resized_rgb = cv2.resize(rgb_frame, (300, 300))
            resized_rgb = cv2.rotate(resized_rgb, cv2.ROTATE_180)
            
            frame = cam.requestFrame(2000)
            if frame is not None and isinstance(frame, ac.DepthData):
                depth_buf = frame.depth_data
                confidence_buf = frame.confidence_data

                depth_buf = cv2.rotate(depth_buf, cv2.ROTATE_180)
                confidence_buf = cv2.rotate(confidence_buf, cv2.ROTATE_180)

                depth_buf = cv2.medianBlur(depth_buf, 5)

                result_image = (depth_buf * color_scale).astype(np.uint8)
                result_image = cv2.applyColorMap(result_image, cv2.COLORMAP_RAINBOW)

                result_image, black_mask, valid_mask = getPreviewRGB(result_image, confidence_buf, depth_buf, max_depth_value)
                depth_buf[black_mask] = 4000

                classified_mask = classify_surface_by_slope(depth_buf)

                opened_mask = cv2.morphologyEx(classified_mask, cv2.MORPH_OPEN, open_kernel, iterations=1)
                cleaned_mask = cv2.morphologyEx(opened_mask, cv2.MORPH_CLOSE, bridge_kernel, iterations=1)
                cleaned_mask = cv2.morphologyEx(cleaned_mask, cv2.MORPH_CLOSE, horizontal_kernel, iterations=1)

                if final_mask is None:
                    final_mask = np.zeros_like(classified_mask)
                else:
                    final_mask.fill(0)

                contours, _ = cv2.findContours(cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                valid_contours = []
                for cnt in contours:
                    area = cv2.contourArea(cnt)
                    if area > 40:
                        valid_contours.append(cnt)
                
                if valid_contours:
                    cv2.drawContours(final_mask, valid_contours, -1, 255, thickness=-1)
                
                # Resize depth, mask and confidence to match dimensions
                resized_depth = cv2.resize(depth_buf.astype(np.uint16), (w, h))
                resized_mask = cv2.resize(final_mask, (w, h))
                resized_confidence = cv2.resize(confidence_buf.astype(np.uint8), (w, h))
                
                # Write to shared memory
                if shm_mask and shm_depth and shm_rgb and shm_confidence:
                    mask_array = np.ndarray((h, w), dtype=np.uint8, buffer=shm_mask.buf)
                    depth_array = np.ndarray((h, w), dtype=np.uint16, buffer=shm_depth.buf)
                    rgb_array = np.ndarray((300, 300, 3), dtype=np.uint8, buffer=shm_rgb.buf)
                    confidence_array = np.ndarray((h, w), dtype=np.uint8, buffer=shm_confidence.buf)
                    
                    mask_array[:] = resized_mask[:]
                    depth_array[:] = resized_depth[:]
                    rgb_array[:] = resized_rgb[:]
                    confidence_array[:] = resized_confidence[:]

                cam.releaseFrame(frame)

            key = cv2.waitKey(1)
            if key == ord("q"):
                break
                
    finally:
        # Cleanup shared memory
        picam2.stop()
        if shm_mask:
            shm_mask.close()
            shm_mask.unlink()
        if shm_depth:
            shm_depth.close()
            shm_depth.unlink()
        if shm_rgb:
            shm_rgb.close()
            shm_rgb.unlink()
        if shm_confidence:
            shm_confidence.close()
            shm_confidence.unlink()
        print("Shared memory cleaned up")

    cam.stop()
    cam.close()


if __name__ == "__main__":
    main()
