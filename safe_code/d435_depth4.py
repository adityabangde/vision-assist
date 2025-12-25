import pyrealsense2 as rs
import numpy as np
import cv2

def classify_surface_by_slope(depth_data, max_distance=4.0, window_size=10, step_size=2, slope_threshold=0.01):
    """
    Classify surfaces by slope analysis - adapted for meters
    max_distance: maximum valid depth in meters (beyond this = invalid)
    window_size: vertical window size in pixels for slope calculation
    step_size: horizontal step size for processing columns
    slope_threshold: minimum slope in meters per pixel to detect bump/obstacle
    """
    h, w = depth_data.shape
    classification_mask = np.zeros((h, w), dtype=np.uint8)

    # Create invalid masks
    invalid_max_dist = depth_data > max_distance
    invalid_zero = depth_data == 0
    
    for x in range(0, w, step_size):
        bump = False
        
        depth_col = depth_data[:, x]
        invalid_max_col = invalid_max_dist[:, x]
        invalid_zero_col = invalid_zero[:, x]
        
        for y in range(h - 1, window_size, -1):
            # Skip if invalid data in window
            if (invalid_max_col[y - window_size] or invalid_max_col[y] or 
                invalid_zero_col[y - window_size] or invalid_zero_col[y]):
                continue
                
            top = depth_col[y - window_size]      # Upper point depth in meters
            bottom = depth_col[y]                 # Lower point depth in meters
            slope = (bottom - top) / float(window_size)  # meters per pixel
            
            # Positive slope = object getting closer (bump/obstacle)
            # Negative slope = object getting farther (end of obstacle)
            if slope >= slope_threshold and not bump:
                bump = True
            elif slope < 0 and bump:
                bump = False
                
            if bump:
                classification_mask[y, x] = 255
                # Fill adjacent pixel for thicker detection
                if x + 1 < w:
                    classification_mask[y, x + 1] = 255
    
    return classification_mask

def detect_obstacles_by_distance(depth_data, obstacle_distance=1.0):
   # Create mask for all pixels closer than obstacle_distance
   obstacle_mask = np.zeros(depth_data.shape, dtype=np.uint8)
   
   # Mark all pixels closer than obstacle_distance as obstacles (excluding 0 values)
   valid_pixels = (depth_data > 0) & (depth_data < obstacle_distance)
   obstacle_mask[valid_pixels] = 255
   
   return obstacle_mask

def create_obstacle_contours(mask, min_area=100):
   # Find contours
   contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
   
   # Filter small contours and create convex hulls
   obstacle_contours = []
   for contour in contours:
       if cv2.contourArea(contour) > min_area:
           hull = cv2.convexHull(contour)
           obstacle_contours.append(hull)
   
   return obstacle_contours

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

# Get depth scale (units) from sensor
depth_scale = depth_sensor.get_depth_scale()

# Hardware settings
depth_sensor.set_option(rs.option.laser_power, 150)  # 0-360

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
##       depth_frame = hole_filling.process(depth_frame)

       # Convert to images
       color_image = np.asanyarray(color_frame.get_data())
       colorized_depth = np.asanyarray(colorizer.colorize(depth_frame).get_data())
       
       # Get depth data in meters using depth scale (AFTER all filters)
       depth_data_raw = np.asanyarray(depth_frame.get_data()).astype(np.float32)
       depth_data_m = depth_data_raw * depth_scale
       
       # SURFACE CLASSIFICATION by slope analysis
       slope_obstacles = classify_surface_by_slope(
           depth_data_m,
           max_distance=4.0,      # 4 meters max valid distance
           window_size=10,        # 10 pixel window for slope calculation  
           step_size=2,           # Process every 2nd column for speed
           slope_threshold=0.008  # 8mm per pixel slope threshold
       )
       
       # DISTANCE-BASED obstacle detection (your original method)
       distance_obstacles = detect_obstacles_by_distance(depth_data_m, obstacle_distance=1.0)
       
       # COMBINE both methods
       combined_mask = cv2.bitwise_or(slope_obstacles, distance_obstacles)
       
       # Create contours from combined mask
       obstacle_contours = create_obstacle_contours(combined_mask, min_area=50)
       
       # Resize color image to match processed depth dimensions
       color_resized = cv2.resize(color_image, (depth_data_m.shape[1], depth_data_m.shape[0]))
       
       # Draw contours on resized color image
       color_with_obstacles = color_resized.copy()
       cv2.drawContours(color_with_obstacles, obstacle_contours, -1, (0, 255, 0), 2)
       
       # Display windows
       cv2.imshow('Color with Obstacles', color_with_obstacles)
       cv2.imshow('Depth', colorized_depth)
       cv2.imshow('Slope Classification', slope_obstacles)
       cv2.imshow('Distance Detection', distance_obstacles)
       
       if cv2.waitKey(1) & 0xFF == ord('q'):
           break
           
finally:
   pipeline.stop()
   cv2.destroyAllWindows()
