import cv2
import numpy as np
import ArducamDepthCamera as ac

confidence_value = 0

def getPreviewRGB(preview: np.ndarray, confidence: np.ndarray) -> np.ndarray:
    preview = np.nan_to_num(preview)
    preview[confidence < confidence_value] = (0, 0, 0)
    return preview

def on_confidence_changed(value):
    global confidence_value
    confidence_value = value

def main():
    print("Arducam Depth Camera Demo.")
    print("  SDK version:", ac.__version__)

    cam = ac.ArducamCamera()
    cfg_path = None

    ret = 0
    if cfg_path is not None:
        ret = cam.openWithFile(cfg_path, 0)
    else:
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
    cv2.namedWindow("sobel_preview", cv2.WINDOW_AUTOSIZE)

    if info.device_type == ac.DeviceType.VGA:
        cv2.createTrackbar("confidence", "preview", confidence_value, 255, on_confidence_changed)

    while True:
        frame = cam.requestFrame(2000)
        if frame is not None and isinstance(frame, ac.DepthData):
            depth_buf = frame.depth_data
            confidence_buf = frame.confidence_data

            # Process for preview
            result_image = (depth_buf * (255.0 / r)).astype(np.uint8)
            result_image = cv2.applyColorMap(result_image, cv2.COLORMAP_RAINBOW)
            result_image = getPreviewRGB(result_image, confidence_buf)

            # Sobel processing
            depth_f32 = depth_buf.astype(np.float32)
            sobel_x = cv2.Sobel(depth_f32, cv2.CV_64F, 1, 0, ksize=3)
            sobel_y = cv2.Sobel(depth_f32, cv2.CV_64F, 0, 1, ksize=3)
            sobel_magnitude = cv2.magnitude(sobel_x, sobel_y)
            sobel_magnitude = np.nan_to_num(sobel_magnitude)

            # Normalize and convert to 8-bit for display
            sobel_display = cv2.normalize(sobel_magnitude, None, 0, 255, cv2.NORM_MINMAX)
            sobel_display = sobel_display.astype(np.uint8)
            sobel_display = cv2.applyColorMap(sobel_display, cv2.COLORMAP_TURBO)

            # Confidence visualization (optional)
            cv2.normalize(confidence_buf, confidence_buf, 1, 0, cv2.NORM_MINMAX)

            # Show images
            cv2.imshow("preview_confidence", confidence_buf)
            cv2.imshow("preview", result_image)
            cv2.imshow("sobel_preview", sobel_display)

            cam.releaseFrame(frame)

        key = cv2.waitKey(1)
        if key == ord("q"):
            break

    cam.stop()
    cam.close()

if __name__ == "__main__":
    main()
