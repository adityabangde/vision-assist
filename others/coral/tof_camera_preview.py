import cv2
import numpy as np
import ArducamDepthCamera as ac

# Global parameters that will be controlled by trackbars
confidence_value = 30
gradient_threshold = 10  # Multiplied by 0.01 for actual use
min_contour_area = 500
morph_kernel_size = 5

def on_confidence_changed(value):
    global confidence_value
    confidence_value = value

def on_gradient_threshold_changed(value):
    global gradient_threshold
    gradient_threshold = value

def on_min_area_changed(value):
    global min_contour_area
    min_contour_area = value

def on_kernel_size_changed(value):
    global morph_kernel_size
    morph_kernel_size = value if value % 2 == 1 else value + 1  # Ensure odd number
def detect_surfaces(depth_data: np.ndarray, confidence_data: np.ndarray, depth_range: float) -> tuple:
    """
    Detect flat and vertical surfaces using depth gradients
    Returns depth image with colored boxes for different surfaces
    """
    depth_data = cv2.rotate(depth_data, cv2.ROTATE_90_COUNTERCLOCKWISE)
    confidence_data = cv2.rotate(confidence_data, cv2.ROTATE_90_COUNTERCLOCKWISE)

    # Normalize depth data
    depth_normalized = (depth_data * (255.0 / depth_range)).astype(np.uint8)
    
    # Calculate depth gradients
    kernel_size = morph_kernel_size
    gradient_y = cv2.Sobel(depth_data, cv2.CV_64F, 0, 1, ksize=kernel_size)
    gradient_x = cv2.Sobel(depth_data, cv2.CV_64F, 1, 0, ksize=kernel_size)
    
    # Create masks for flat and vertical surfaces
    flat_mask = np.zeros_like(depth_normalized)
    vertical_mask = np.zeros_like(depth_normalized)
    
    # Use gradient_threshold from trackbar (convert to float)
    grad_thresh = gradient_threshold * 0.01
    
    # Detect flat surfaces (small gradients in both directions)
    flat_regions = (np.abs(gradient_x) < grad_thresh) & (np.abs(gradient_y) < grad_thresh)
    flat_mask[flat_regions & (confidence_data > confidence_value)] = 255
    
    # Detect vertical surfaces (large gradient in at least one direction)
    vertical_regions = (np.abs(gradient_x) > grad_thresh) | (np.abs(gradient_y) > grad_thresh)
    vertical_mask[vertical_regions & (confidence_data > confidence_value)] = 255
    
    # Apply morphological operations
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    flat_mask = cv2.morphologyEx(flat_mask, cv2.MORPH_CLOSE, kernel)
    vertical_mask = cv2.morphologyEx(vertical_mask, cv2.MORPH_CLOSE, kernel)
    
    # Create colored depth map for visualization
    depth_colored = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_RAINBOW)
    surface_vis = depth_colored.copy()
    
    # Find and draw contours for flat surfaces (green)
    flat_contours, _ = cv2.findContours(flat_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    flat_count = 0
    for contour in flat_contours:
        if cv2.contourArea(contour) > min_contour_area:
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(surface_vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
            avg_depth = np.mean(depth_data[y:y+h, x:x+w])
            cv2.putText(surface_vis, f'Flat {avg_depth:.2f}m', (x, y - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            flat_count += 1
    
    # Find and draw contours for vertical surfaces (red)
    vertical_contours, _ = cv2.findContours(vertical_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    vertical_count = 0
    for contour in vertical_contours:
        if cv2.contourArea(contour) > min_contour_area:
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(surface_vis, (x, y), (x + w, y + h), (255, 255, 255), 2)
            avg_depth = np.mean(depth_data[y:y+h, x:x+w])
            cv2.putText(surface_vis, f'Vertical {avg_depth:.2f}m', (x, y - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            vertical_count += 1
    
    # Add detection statistics to the image
##    stats_text = f'Flat: {flat_count}, Vertical: {vertical_count}'
##    cv2.putText(surface_vis, stats_text, (10, 30), 
##                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    return depth_colored, surface_vis
def main():
    print("Arducam Depth Camera Surface Detection Demo")
    print("Adjustable Parameters:")
    print("- Confidence: Minimum confidence value for depth measurements")
    print("- Gradient Threshold: Sensitivity for detecting surface changes")
    print("- Min Area: Minimum area to consider as a valid surface")
    print("- Kernel Size: Size of morphological operations kernel")
    
    cam = ac.ArducamCamera()
    
    start_index =0
    end_index = 1000
    for index in range(start_index, end_index + 1):
        ret = cam.open(ac.Connection.CSI, index)
        if ret != 0:
            print("Failed to start camera. Error code:", ret)
##            cam.close()
##            return
        if ret == 0:
            print(f"Successfully opened camera at index {index}")
            break
        else:
            print(f"Failed to open camera at index {index}. Error code: {ret}")
    print("No available cameras found in the specified range.")
        
    ret = cam.start(ac.FrameType.DEPTH)
    if ret != 0:
        print("Failed to start camera. Error code:", ret)
        cam.close()
        return

    depth_range = cam.getControl(ac.Control.RANGE)
    info = cam.getCameraInfo()
    print(f"Camera resolution: {info.width}x{info.height}")

    # Create windows and trackbars
    cv2.namedWindow("Controls", cv2.WINDOW_NORMAL)
##    cv2.namedWindow("Depth", cv2.WINDOW_AUTOSIZE)
    cv2.namedWindow("Surface Detection", cv2.WINDOW_AUTOSIZE)

    # Create trackbars
    cv2.createTrackbar("Confidence", "Controls", confidence_value, 255, on_confidence_changed)
    cv2.createTrackbar("Gradient Threshold", "Controls", gradient_threshold, 100, on_gradient_threshold_changed)
    cv2.createTrackbar("Min Area", "Controls", min_contour_area, 5000, on_min_area_changed)
    cv2.createTrackbar("Kernel Size", "Controls", morph_kernel_size, 15, on_kernel_size_changed)

    while True:
        frame = cam.requestFrame(2000)
        if frame is not None and isinstance(frame, ac.DepthData):
            depth_preview, surface_vis = detect_surfaces(
                frame.depth_data, frame.confidence_data, depth_range
            )
            
            # Show results
##            cv2.imshow("Depth", depth_preview)
##            cv2.imshow("Surface Detection", surface_vis)
##            resized_depth = cv2.resize(depth_preview, (480, 360), interpolation=cv2.INTER_NEAREST)
            resized_surface = cv2.resize(surface_vis, (640, 480), interpolation=cv2.INTER_NEAREST)
##            cv2.imshow("Depth", resized_depth)
            cv2.imshow("Surface Detection", resized_surface)
            
            cam.releaseFrame(frame)
            
        key = cv2.waitKey(1)
        if key == ord("q"):
            break

    cam.stop()
    cam.close()

if __name__ == "__main__":
    main()
