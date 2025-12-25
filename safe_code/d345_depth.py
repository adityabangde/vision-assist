import pyrealsense2 as rs
import numpy as np
import cv2

# Configure streams
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

# Start streaming
profile = pipeline.start(config)

# Get device and depth sensor for hardware settings
device = profile.get_device()
depth_sensor = device.first_depth_sensor()

# Hardware settings
# Laser power control
depth_sensor.set_option(rs.option.laser_power, 150)  # 0-360

# Note: D435 doesn't support confidence_threshold option
# Only newer models like D455/D465 have this feature

# Create alignment object to align depth to color
align_to = rs.stream.color
align = rs.align(align_to)

# Create colorizer (same as RealSense Viewer)
colorizer = rs.colorizer()

# POST-PROCESSING FILTERS (same as RealSense Viewer)
decimation = rs.decimation_filter()
spatial = rs.spatial_filter() 
temporal = rs.temporal_filter()
hole_filling = rs.hole_filling_filter()
depth_to_disparity = rs.disparity_transform(True)
disparity_to_depth = rs.disparity_transform(False)

# CONFIDENCE FILTER - similar to ArduCam ToF confidence
threshold_filter = rs.threshold_filter()
threshold_filter.set_option(rs.option.min_distance, 0.1)  # Min distance in meters
threshold_filter.set_option(rs.option.max_distance, 4.0)  # Max distance in meters

try:
    while True:
        frames = pipeline.wait_for_frames()
        
        # Align depth frame to color frame
        aligned_frames = align.process(frames)
        depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()
        
        if not depth_frame or not color_frame:
            continue
        
        # Apply confidence/threshold filter first
        depth_frame = threshold_filter.process(depth_frame)
        
        # Apply other filters
        depth_frame = decimation.process(depth_frame)
        depth_frame = depth_to_disparity.process(depth_frame)
        depth_frame = spatial.process(depth_frame)
        depth_frame = temporal.process(depth_frame)
        depth_frame = disparity_to_depth.process(depth_frame)
        depth_frame = hole_filling.process(depth_frame)
        
        # Convert to images
        color_image = np.asanyarray(color_frame.get_data())
        colorized_depth = np.asanyarray(colorizer.colorize(depth_frame).get_data())
        
        # Resize color image to match depth after decimation
        color_resized = cv2.resize(color_image, (colorized_depth.shape[1], colorized_depth.shape[0]))
        
        # Display side by side
        images = np.hstack((color_resized, colorized_depth))
        cv2.imshow('RealSense Viewer', images)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
finally:
    pipeline.stop()
    cv2.destroyAllWindows()
