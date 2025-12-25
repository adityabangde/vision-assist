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


def classify_surface_numpy_trend(depth_data):
    """NumPy optimized trend analysis - fast and accurate"""
    h, w = depth_data.shape
    classification_mask = np.zeros((h, w), dtype=np.uint8)

    # Reduce depth resolution for noise robustness
    simplified_depth = (depth_data * 0.01).astype(np.uint8)

    window_size = 10
    step_size = 2  # Skip every other column for speed

    # Pre-compute x array for regression (same for all windows)
    x_indices = np.arange(window_size, dtype=np.float32)
    x_mean = x_indices.mean()
    x_centered = x_indices - x_mean
    x_variance = np.sum(x_centered**2)

    # Vectorized masks for invalid data
    invalid_4000 = depth_data == 4000
    invalid_zero = simplified_depth == 0

    for x in range(0, w, step_size):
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

            # Get window data for trend analysis
            window_data = simplified_col[y - window_size:y].astype(np.float32)
            valid_mask = window_data != 0
            
            if np.sum(valid_mask) < 6:  # Need at least 6 points for reliable trend
                continue
                
            # Use only valid data points
            valid_data = window_data[valid_mask]
            valid_x = x_indices[valid_mask]
            
            if len(valid_data) < 6:
                continue
            
            # NumPy optimized linear regression
            x_mean_valid = valid_x.mean()
            y_mean_valid = valid_data.mean()
            
            # Calculate slope using NumPy vectorized operations
            x_centered_valid = valid_x - x_mean_valid
            y_centered_valid = valid_data - y_mean_valid
            
            numerator = np.sum(x_centered_valid * y_centered_valid)
            denominator = np.sum(x_centered_valid**2)
            
            if denominator == 0:
                continue
                
            slope = numerator / denominator
            
            # Quick R-squared calculation
            y_pred = slope * x_centered_valid + y_mean_valid
            ss_res = np.sum((valid_data - y_pred)**2)
            ss_tot = np.sum(y_centered_valid**2)
            
            r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
            
            # Enhanced obstacle detection with confidence scoring
            # High confidence detections
            strong_trend = slope > 0.4 and r_squared > 0.6
            moderate_trend_high_conf = slope > 0.25 and r_squared > 0.8
            steep_trend = slope > 0.6 and r_squared > 0.4
            
            # Medium confidence detections
            decent_trend = slope > 0.3 and r_squared > 0.5
            
            # Obstacle detected if any condition is met
            obstacle_condition = strong_trend or moderate_trend_high_conf or steep_trend or decent_trend
            
            if obstacle_condition and not bump:
                bump = True
            elif slope < -0.15 and bump:  # Negative trend ends obstacle
                bump = False
                
            if bump:
                classification_mask[y, x] = 255
                # Fill adjacent columns for continuity since we're skipping columns
                if x + 1 < w:
                    classification_mask[y, x + 1] = 255

    return classification_mask


def main():
    print("Arducam Depth Camera Demo with NumPy Optimized Trend Analysis.")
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

            # Surface classification using NumPy optimized trend analysis
            classified_mask = classify_surface_numpy_trend(depth_buf)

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
            
            cv2.imshow("numpy_trend_detection", final_mask)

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
