import pyrealsense2 as rs
import numpy as np
import cv2

def ransac_ground_plane(depth_data, iterations=50, threshold=0.05, min_points=1000):
    """
    Find ground plane using RANSAC - optimized for RPi 5
    """
    height, width = depth_data.shape
    
    # Use only bottom half for ground detection (faster)
    ground_region = depth_data[height//2:, :]
    
    # Get valid points (non-zero depth)
    valid_mask = ground_region > 0
    if np.sum(valid_mask) < min_points:
        return None
    
    # Get coordinates of valid points
    y_coords, x_coords = np.where(valid_mask)
    z_coords = ground_region[valid_mask]
    
    # Convert to 3D points (simplified camera model)
    points_3d = np.column_stack([x_coords, y_coords + height//2, z_coords])
    
    best_plane = None
    best_inliers = 0
    
    for _ in range(iterations):
        # Randomly select 3 points
        idx = np.random.choice(len(points_3d), 3, replace=False)
        sample_points = points_3d[idx]
        
        # Calculate plane equation: ax + by + cz + d = 0
        v1 = sample_points[1] - sample_points[0]
        v2 = sample_points[2] - sample_points[0]
        normal = np.cross(v1, v2)
        
        if np.linalg.norm(normal) == 0:
            continue
            
        normal = normal / np.linalg.norm(normal)
        d = -np.dot(normal, sample_points[0])
        
        # Count inliers
        distances = np.abs(np.dot(points_3d, normal) + d)
        inliers = np.sum(distances < threshold)
        
        if inliers > best_inliers:
            best_inliers = inliers
            best_plane = (normal, d)
    
    return best_plane

def remove_ground_plane(depth_data, plane_params, threshold=0.05):
    """
    Remove ground plane from depth data
    """
    if plane_params is None:
        return depth_data
    
    normal, d = plane_params
    height, width = depth_data.shape
    
    # Create 3D coordinates for all pixels
    y_coords, x_coords = np.meshgrid(np.arange(height), np.arange(width), indexing='ij')
    
    # Only process valid depth pixels
    valid_mask = depth_data > 0
    if not np.any(valid_mask):
        return depth_data
    
    # Create 3D points
    points_3d = np.column_stack([
        x_coords[valid_mask],
        y_coords[valid_mask], 
        depth_data[valid_mask]
    ])
    
    # Calculate distance to plane
    distances = np.abs(np.dot(points_3d, normal) + d)
    
    # Create output depth data
    result = depth_data.copy()
    
    # Remove ground points (set to 0)
    ground_indices = np.where(valid_mask)
    ground_mask = distances < threshold
    result[ground_indices[0][ground_mask], ground_indices[1][ground_mask]] = 0
    
    return result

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

# RANSAC variables
ground_plane = None
frame_count = 0
update_plane_every = 10  # Update ground plane every 10 frames for performance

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
       
       # RANSAC Ground Plane Removal (update every N frames for performance)
       if frame_count % update_plane_every == 0:
           ground_plane = ransac_ground_plane(depth_data_m, iterations=30, threshold=0.08)
    
       # Remove ground plane from depth data
       depth_no_ground = remove_ground_plane(depth_data_m, ground_plane, threshold=0.8)
       
       # Obstacle detection on ground-removed data
       obstacle_mask = detect_obstacles_by_distance(depth_no_ground, obstacle_distance=3.0)
       obstacle_contours = create_obstacle_contours(obstacle_mask, min_area=100)
       
       # Resize color image to match processed depth dimensions
       color_resized = cv2.resize(color_image, (depth_data_m.shape[1], depth_data_m.shape[0]))
       
       # Draw contours on resized color image
       color_with_obstacles = color_resized.copy()
       cv2.drawContours(color_with_obstacles, obstacle_contours, -1, (0, 255, 0), 2)
       
       # Display in separate windows
       cv2.imshow('Color with Obstacles', color_with_obstacles)
       cv2.imshow('Depth', colorized_depth)
       
       frame_count += 1
       
       if cv2.waitKey(1) & 0xFF == ord('q'):
           break
           
finally:
   pipeline.stop()
   cv2.destroyAllWindows()
