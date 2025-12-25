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
max_depth_value = 900  # Set by variable, not via trackbar

selectRect, followRect = UserRect(), UserRect()


def getPreviewRGB(preview: np.ndarray, confidence: np.ndarray, depth: np.ndarray, max_depth=1500):
    preview = np.nan_to_num(preview)
    mask = confidence < confidence_value
    
    depth_mask = depth <= max_depth
    valid_mask = np.logical_and(mask, depth_mask)
    preview[mask] = (0, 0, 0)
    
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
    classification_mask = np.full_like(depth_data, fill_value=0, dtype=np.uint8)

    simplified_depth = (depth_data / 100).astype(np.uint8)  # Reduce depth resolution for noise robustness

    window_size = 10

    for x in range(w):
        bump = False
        for y in range(h - 1, 0, -1):
            top = int(simplified_depth[y - window_size, x])
            bottom = int(simplified_depth[y, x])

            if depth_data[y - window_size, x] == 4000 or depth_data[y, x] == 4000:
                continue

            if top == 0 or bottom == 0:
                continue

            slope = (bottom - top) / float(window_size)
            current_slope = (bottom - top) / float(window_size)
            
            if slope >= 0.1 and not bump:
                bump = True
            elif slope < 0  and bump:
                bump = False

##            if slope >= 0.1:
##                bump = not bump  # <-- toggle the state!
                
            if bump:
                classification_mask[y, x] = 255  # Mark black pixel

    return classification_mask

def main():
    print("Arducam Depth Camera Demo.")
    print("  SDK version:", ac.__version__)

    cam = ac.ArducamCamera()
    cfg_path = None

    black_color = (0, 0, 0)
    white_color = (255, 255, 255)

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

            # Map to color image
            result_image = (depth_buf * (255.0 / r)).astype(np.uint8)
            result_image = cv2.applyColorMap(result_image, cv2.COLORMAP_RAINBOW)

            result_image, black_mask, valid_mask = getPreviewRGB(result_image, confidence_buf, depth_buf, max_depth_value)
            depth_buf[black_mask] = 4000

            # Surface classification using slope analysis (only edges)
            classified_mask = classify_surface_by_slope(depth_buf)

            # Step 1: Remove small white noise using morphological opening
            open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            opened_mask = cv2.morphologyEx(classified_mask, cv2.MORPH_OPEN, open_kernel)

            # Step 2: Fill small gaps using morphological closing
            close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            cleaned_mask = cv2.morphologyEx(opened_mask, cv2.MORPH_CLOSE, close_kernel)

            # Find contours for object edges only
            final_mask = np.zeros_like(classified_mask)
            contours, _ = cv2.findContours(cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area > 40:  # Adjust area threshold if needed
                    cv2.drawContours(final_mask, [cnt], -1, 255, thickness=-1)
            cv2.imshow("preview_mask", final_mask)

            contours, _ = cv2.findContours(final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area > 20:                    
##                    # Regularize to rectangle
##                    rect = cv2.minAreaRect(cnt)
##                    box = cv2.boxPoints(rect)
##                    box = box.astype(np.int32)
##                    cv2.drawContours(result_image, [box], -1, (255, 0, 0), 2)
                    
##                    hull = cv2.convexHull(cnt)
##                    cv2.drawContours(result_image, [hull], -1, (0, 255, 0), 2)
                    
                    hull = cv2.convexHull(cnt)
                    epsilon = 0.005 * cv2.arcLength(hull, True)
                    approx = cv2.approxPolyDP(hull, epsilon, True)
                    cv2.drawContours(result_image, [approx], -1, (0, 255, 0), 2)
                    
##                    epsilon = 0.0001 * cv2.arcLength(cnt, True)
##                    approx = cv2.approxPolyDP(cnt, epsilon, True)
##                    cv2.drawContours(result_image, [approx], -1, (0, 255, 0), 2)
                                        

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
