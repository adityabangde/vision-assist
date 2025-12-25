import cv2
import numpy as np
from multiprocessing import shared_memory

confidence_value = 30

def getPreviewRGB(preview: np.ndarray, mask: np.ndarray) -> np.ndarray:
    preview = np.nan_to_num(preview)
    # Create contours from mask and overlay on RGB preview
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 20:
            hull = cv2.convexHull(cnt)
            cv2.drawContours(preview, [hull], -1, (0, 255, 0), 2)
    return preview

def on_confidence_changed(value):
    global confidence_value
    confidence_value = value

def main():
    print("Shared Memory Depth Camera Viewer")
    
    # Connect to existing shared memory
    try:
        shm_mask = shared_memory.SharedMemory(name='obstacle_mask')
        shm_depth = shared_memory.SharedMemory(name='filtered_depth')
    except FileNotFoundError:
        print("Shared memory not found. Make sure the main script is running.")
        return
    except Exception as e:
        print(f"Error connecting to shared memory: {e}")
        return

    h, w = 180, 240
    r = 4000  # Depth range from main script
    
    cv2.namedWindow("preview", cv2.WINDOW_AUTOSIZE)
    cv2.createTrackbar("confidence", "preview", confidence_value, 255, on_confidence_changed)

    try:
        while True:
            # Read from shared memory
            mask_array = np.ndarray((h, w), dtype=np.uint8, buffer=shm_mask.buf)
            depth_array = np.ndarray((h, w), dtype=np.uint16, buffer=shm_depth.buf)
            
            # Create copies
            mask_buf = mask_array.copy()
            depth_buf = depth_array.copy()


            # Create RGB preview same as original
            result_image = (depth_buf * (255.0 / r)).astype(np.uint8)
            result_image = cv2.applyColorMap(result_image, cv2.COLORMAP_RAINBOW)
            
            # Apply contours from mask to RGB preview
            result_image = getPreviewRGB(result_image, mask_buf)

            cv2.imshow("preview", result_image)

            key = cv2.waitKey(1)
            if key == ord("q"):
                break
                
    except Exception as e:
        print(f"Error: {e}")
    finally:
        shm_mask.close()
        shm_depth.close()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()


if __name__ == "__main__":
    main()
