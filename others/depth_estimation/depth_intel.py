#!/usr/bin/env python3
import pyrealsense2 as rs
import numpy as np
import cv2

# Initialize camera
pipeline = rs.pipeline()
config = rs.config()

# Configure streams
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
config.enable_stream(rs.stream.infrared, 1, 640, 480, rs.format.y8, 30)  # Left IR camera
config.enable_stream(rs.stream.infrared, 2, 640, 480, rs.format.y8, 30)  # Right IR camera

# Start camera
pipeline.start(config)

print("RealSense D435 Simple Stereo + Depth")
print("NOTE: D435 uses STEREO VISION (not laser/LiDAR)")
print("Press 'q' to quit")

try:
    while True:
        # Get frames
        frames = pipeline.wait_for_frames()
        
        # Get individual frames
        depth_frame = frames.get_depth_frame()
        color_frame = frames.get_color_frame()
        ir1_frame = frames.get_infrared_frame(1)  # Left IR
        ir2_frame = frames.get_infrared_frame(2)  # Right IR
        
        if not (depth_frame and color_frame and ir1_frame and ir2_frame):
            continue
        
        # Convert to numpy arrays
        depth_image = np.asanyarray(depth_frame.get_data())
        color_image = np.asanyarray(color_frame.get_data())
        ir1_image = np.asanyarray(ir1_frame.get_data())
        ir2_image = np.asanyarray(ir2_frame.get_data())
        
        # Create depth colormap
        depth_colormap = cv2.applyColorMap(
            cv2.convertScaleAbs(depth_image, alpha=0.03), 
            cv2.COLORMAP_JET
        )
        
        # Convert IR to color for display
        ir1_color = cv2.cvtColor(ir1_image, cv2.COLOR_GRAY2BGR)
        ir2_color = cv2.cvtColor(ir2_image, cv2.COLOR_GRAY2BGR)
        
        # Add labels
        cv2.putText(color_image, "Color", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(depth_colormap, "Depth (Stereo)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(ir1_color, "Left IR Camera", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(ir2_color, "Right IR Camera", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Arrange in 2x2 grid
        top_row = np.hstack((color_image, depth_colormap))
        bottom_row = np.hstack((ir1_color, ir2_color))
        display = np.vstack((top_row, bottom_row))
        
        # Show center distance
        center_distance = depth_frame.get_distance(320, 240)
        cv2.putText(display, f"Center: {center_distance:.2f}m", (10, display.shape[0] - 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        
        cv2.imshow('D435 Stereo Depth (NO LIDAR)', display)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    pipeline.stop()
    cv2.destroyAllWindows()
    print("Camera stopped")
