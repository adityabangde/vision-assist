import cv2
import numpy as np
import ArducamDepthCamera as ac


class UserRect:
    def __init__(self) -> None:
        self.start_x = 0
        self.start_y = 0
        self.end_x = 0
        self.end_y = 0

    @property
    def rect(self):
        return (
            self.start_x,
            self.start_y,
            self.end_x - self.start_x,
            self.end_y - self.start_y,
        )

    @property
    def slice(self):
        return (slice(self.start_y, self.end_y), slice(self.start_x, self.end_x))

    @property
    def empty(self):
        return self.start_x == self.end_x and self.start_y == self.end_y


confidence_value = 20
max_depth_value = 900

selectRect, followRect = UserRect(), UserRect()


def getPreviewRGB(preview: np.ndarray, confidence: np.ndarray, depth: np.ndarray, max_depth=1500):
    preview = np.nan_to_num(preview)
    mask = confidence < confidence_value
    
    depth_mask = depth <= max_depth
    valid_mask = np.logical_and(mask, depth_mask)
    preview[mask] = 0
    
    return preview, mask, valid_mask


def on_mouse(event, x, y, flags, param):
    global selectRect, followRect

    if event == cv2.EVENT_LBUTTONDOWN:
        pass
    elif event == cv2.EVENT_LBUTTONUP:
        selectRect.start_x = x - 4
        selectRect.start_y = y - 4
        selectRect.end_x = x + 4
        selectRect.end_y = y + 4
    else:
        followRect.start_x = x - 4
        followRect.start_y = y - 4
        followRect.end_x = x + 4
        followRect.end_y = y + 4


def on_confidence_changed(value):
    global confidence_value
    confidence_value = value


def usage(argv0):
    print("Usage: python " + argv0 + " [options]")
    print("Available options are:")
    print(" -d        Choose the video to use")


def classify_surface_by_slope(depth_data):
    h, w = depth_data.shape
    classification_mask = np.zeros((h, w), dtype=np.uint8)

    # Reduce depth resolution for noise robustness - use multiplication for speed
    simplified_depth = (depth_data * 0.01).astype(np.uint8)  # Faster than division

    window_size = 10
    step_size = 2  # Skip every other column for 2x speed boost

    # Vectorized masks for invalid data
    invalid_4000 = depth_data == 4000
    invalid_zero = simplified_depth == 0

    for x in range(0, w, step_size):  # Skip columns for speed
        bump = False
        
        # Extract column data once
        depth_col = depth_data[:, x]
        simplified_col = simplified_depth[:, x]
        invalid_4000_col = invalid_4000[:, x]
        invalid_zero_col = invalid_zero[:, x]
        
        for y in range(h - 1, window_size, -1):
            # Skip invalid data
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
                # Fill adjacent columns for continuity since we're skipping columns
                if x + 1 < w:
                    classification_mask[y, x + 1] = 255

    return classification_mask


def main():
    print("Arducam Depth Camera Demo.")
    print("  SDK version:", ac.__version__)

    cam = ac.ArducamCamera()
    cfg_path = None

    black_color = (0, 0, 0)
    white_color = (255, 255, 255)
    
    # Pre-create morphological kernels - use smaller kernels for speed
    open_kernel = np.ones((2, 2), np.uint8)  # Smaller kernel, much faster
    close_kernel = np.ones((3, 3), np.uint8)  # Smaller kernel
    
    # Pre-allocate reusable arrays
    temp_mask = None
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

    cv2.namedWindow("preview", cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback("preview", on_mouse)

    if info.device_type == ac.DeviceType.VGA:
        cv2.createTrackbar("confidence", "preview", confidence_value, 255, on_confidence_changed)

    # Pre-compute color mapping scale
    color_scale = 255.0 / r
    
    frame_count = 0

    while True:
        frame = cam.requestFrame(2000)
        if frame is not None and isinstance(frame, ac.DepthData):
            depth_buf = frame.depth_data
            confidence_buf = frame.confidence_data

            # Rotate both depth and confidence data by 180 degrees
            depth_buf = cv2.rotate(depth_buf, cv2.ROTATE_180)
            confidence_buf = cv2.rotate(confidence_buf, cv2.ROTATE_180)

            # Apply median filter to reduce noise
            depth_buf = cv2.medianBlur(depth_buf, 5)

            # Faster color mapping
            result_image = (depth_buf * color_scale).astype(np.uint8)
            result_image = cv2.applyColorMap(result_image, cv2.COLORMAP_RAINBOW)

            result_image, black_mask, valid_mask = getPreviewRGB(result_image, confidence_buf, depth_buf, max_depth_value)
            depth_buf[black_mask] = 4000

            # Surface classification using optimized slope analysis
            classified_mask = classify_surface_by_slope(depth_buf)

            # Faster morphological operations with smaller kernels
            opened_mask = cv2.morphologyEx(classified_mask, cv2.MORPH_OPEN, open_kernel, iterations=1)
            
            # Use larger closing kernel specifically to connect nearby contours of same object
            bridge_kernel = np.ones((9, 9), np.uint8)  # Larger kernel to bridge gaps
            cleaned_mask = cv2.morphologyEx(opened_mask, cv2.MORPH_CLOSE, bridge_kernel, iterations=1)
            
            # Optional: Additional horizontal bridging for objects split vertically
            horizontal_kernel = np.ones((1, 12), np.uint8)  # Horizontal line to connect gaps
            cleaned_mask = cv2.morphologyEx(cleaned_mask, cv2.MORPH_CLOSE, horizontal_kernel, iterations=1)

            # Initialize final_mask if needed
            if final_mask is None:
                final_mask = np.zeros_like(classified_mask)
            else:
                final_mask.fill(0)

            # Find contours for object edges only - simplified
            contours, _ = cv2.findContours(cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Pre-filter contours and draw in single pass
            valid_contours = []
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area > 40:
                    valid_contours.append(cnt)
            
            # Draw all valid contours at once
            if valid_contours:
                cv2.drawContours(final_mask, valid_contours, -1, 255, thickness=-1)
            
            cv2.imshow("preview_mask", final_mask)

            # Simplified contour processing for visualization
            for cnt in valid_contours:
                area = cv2.contourArea(cnt)
                if area > 20:
                    # Use simpler approximation - just convex hull without poly approximation
                    hull = cv2.convexHull(cnt)
                    cv2.drawContours(result_image, [hull], -1, (0, 255, 0), 2)

            # Skip confidence display every few frames for speed
            frame_count += 1
            if frame_count % 3 == 0:  # Show confidence every 3rd frame
                cv2.normalize(confidence_buf, confidence_buf, 1, 0, cv2.NORM_MINMAX)
                cv2.imshow("preview_confidence", confidence_buf)

            cv2.rectangle(result_image, followRect.rect, white_color, 1)
            if not selectRect.empty:
                cv2.rectangle(result_image, selectRect.rect, black_color, 2)
                print("select Rect distance:", np.mean(depth_buf[selectRect.slice]))

            cv2.imshow("preview", result_image)
            cam.releaseFrame(frame)

        key = cv2.waitKey(1)
        if key == ord("q"):
            break

    cam.stop()
    cam.close()


if __name__ == "__main__":
    main()
