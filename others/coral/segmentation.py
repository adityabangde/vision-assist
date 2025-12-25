import cv2
import numpy as np
import ArducamDepthCamera as ac
from scipy.ndimage import gaussian_filter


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


confidence_value = 100
selectRect, followRect = UserRect(), UserRect()


def getPreviewRGB(preview: np.ndarray, confidence: np.ndarray) -> np.ndarray:
    preview = np.nan_to_num(preview)
    preview[confidence < confidence_value] = (0, 0, 0)
    return preview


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


def detect_objects_sobel(depth, confidence, threshold=30):
    # Remove low-confidence values
    depth_filtered = np.where(confidence >= confidence_value, depth, 0).astype(np.float32)

    # Smooth the depth to reduce noise
    depth_smooth = gaussian_filter(depth_filtered, sigma=1)

    # Compute gradients
    grad_x = cv2.Sobel(depth_smooth, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(depth_smooth, cv2.CV_32F, 0, 1, ksize=3)
    gradient_magnitude = cv2.magnitude(grad_x, grad_y)

    # Threshold to get edges
    _, edges = cv2.threshold(gradient_magnitude, threshold, 255, cv2.THRESH_BINARY)
    edges = edges.astype(np.uint8)

    # Morphology to close gaps
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    # Find contours (bounding boxes)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return contours


def main():
    print("Arducam Depth Camera with Sobel Object Detection + Mask View")
    print("  SDK version:", ac.__version__)

    cam = ac.ArducamCamera()
    if cam.open(ac.Connection.CSI, 4) != 0:
        print("Failed to open camera.")
        return
    if cam.start(ac.FrameType.DEPTH) != 0:
        print("Failed to start camera.")
        cam.close()
        return

    r = cam.getControl(ac.Control.RANGE)
    info = cam.getCameraInfo()
    print(f"Camera resolution: {info.width}x{info.height}")

    cv2.namedWindow("preview", cv2.WINDOW_AUTOSIZE)
    cv2.namedWindow("object_mask", cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback("preview", on_mouse)

    if info.device_type == ac.DeviceType.VGA:
        cv2.createTrackbar("confidence", "preview", confidence_value, 255, on_confidence_changed)

    while True:
        frame = cam.requestFrame(2000)
        if frame is not None and isinstance(frame, ac.DepthData):
            depth_buf = frame.depth_data
            confidence_buf = frame.confidence_data

            result_image = (depth_buf * (255.0 / r)).astype(np.uint8)
            result_image = cv2.applyColorMap(result_image, cv2.COLORMAP_RAINBOW)
            result_image = getPreviewRGB(result_image, confidence_buf)

            # Create blank mask: white everywhere
            object_mask = np.full(depth_buf.shape, 255, dtype=np.uint8)

            # Detect objects
            contours = detect_objects_sobel(depth_buf, confidence_buf, threshold=30)
            for cnt in contours:
                x, y, w, h = cv2.boundingRect(cnt)
                if w > 10 and h > 10:  # Ignore small regions
                    cv2.rectangle(result_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    object_mask[y:y+h, x:x+w] = 0  # Black inside box

            # Rectangle from user
            if not selectRect.empty:
                cv2.rectangle(result_image, selectRect.rect, (0, 0, 0), 2)
                print("select Rect distance:", np.mean(depth_buf[selectRect.slice]))

            cv2.imshow("preview", result_image)
            cv2.imshow("object_mask", object_mask)

            cam.releaseFrame(frame)

        key = cv2.waitKey(1)
        if key == ord("q"):
            break

    cam.stop()
    cam.close()


if __name__ == "__main__":
    main()
