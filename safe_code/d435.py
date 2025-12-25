import pyrealsense2 as rs
import numpy as np
import cv2

def main():
    # Configure depth and color streams
    pipeline = rs.pipeline()
    config = rs.config()
    
    # Enable streams
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    
    # Start streaming
    profile = pipeline.start(config)
    
    # Get depth sensor for depth scale
    depth_sensor = profile.get_device().first_depth_sensor()
    depth_scale = depth_sensor.get_depth_scale()
    
    print("Depth Scale is: ", depth_scale)
    print("Press 'q' to quit")
    
    try:
        while True:
            # Wait for a coherent pair of frames: depth and color
            frames = pipeline.wait_for_frames()
            depth_frame = frames.get_depth_frame()
            color_frame = frames.get_color_frame()
            
            if not depth_frame or not color_frame:
                continue
            
            # Convert images to numpy arrays
            depth_image = np.asanyarray(depth_frame.get_data())
            color_image = np.asanyarray(color_frame.get_data())
            
            # Get image dimensions
            height, width = color_image.shape[:2]
            center_x, center_y = width // 2, height // 2
            
            # Get distance at center point in meters
            distance_m = depth_frame.get_distance(center_x, center_y)
            
            # Filter: only show data for distances up to 6 meters
            max_distance = 6.0  # 6 meters
            
            # Convert to centimeters
            distance_cm = distance_m * 100
            
            # Check if distance is valid and within range
            is_valid_distance = (distance_m > 0) and (distance_m <= max_distance)
            
            # Set crosshair color based on distance validity
            if is_valid_distance:
                crosshair_color = (0, 255, 0)  # Green for valid distance
            else:
                crosshair_color = (0, 0, 255)  # Red for invalid/out of range
            
            crosshair_size = 20
            crosshair_thickness = 2
            
            # Horizontal line
            cv2.line(color_image, 
                    (center_x - crosshair_size, center_y), 
                    (center_x + crosshair_size, center_y), 
                    crosshair_color, crosshair_thickness)
            
            # Vertical line
            cv2.line(color_image, 
                    (center_x, center_y - crosshair_size), 
                    (center_x, center_y + crosshair_size), 
                    crosshair_color, crosshair_thickness)
            
            # Draw center point
            cv2.circle(color_image, (center_x, center_y), 3, crosshair_color, -1)
            
            # Display distance text based on validity
            if is_valid_distance:
                distance_text = f"Distance: {distance_cm:.1f}cm"
                text_color = (0, 255, 0)  # Green
            else:
                if distance_m == 0:
                    distance_text = "Distance: No Data"
                else:
                    distance_text = f"Distance: >{max_distance*100:.0f}cm (Out of Range)"
                text_color = (0, 0, 255)  # Red
            
            # Font settings
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.7
            font_thickness = 2
            
            # Get text size for positioning
            (text_width, text_height), baseline = cv2.getTextSize(distance_text, font, font_scale, font_thickness)
            
            # Position text below crosshair
            text_x = center_x - text_width // 2
            text_y = center_y + crosshair_size + text_height + 10
            
            # Draw black background for text
            cv2.rectangle(color_image, 
                         (text_x - 5, text_y - text_height - 5), 
                         (text_x + text_width + 5, text_y + baseline + 5), 
                         (0, 0, 0), -1)
            
            # Draw distance text
            cv2.putText(color_image, distance_text, (text_x, text_y), 
                       font, font_scale, text_color, font_thickness)
            
            # Add additional info at top
            info_text = f"Center: ({center_x}, {center_y}) | Max Range: {max_distance}m | Resolution: {width}x{height}"
            cv2.putText(color_image, info_text, (10, 25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Show the image
            cv2.imshow('RealSense RGB with Distance', color_image)
            
            # Break loop on 'q' key press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except Exception as e:
        print(f"An error occurred: {e}")
        
    finally:
        # Stop streaming
        pipeline.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
