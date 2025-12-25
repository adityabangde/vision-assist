from picamera2 import Picamera2
import numpy as np

def main():
    print("\n=== Camera Initialization ===")
    picam2 = Picamera2(camera_num=0)
    
    # Print all camera information
    print("\n=== Camera Modes ===")
    print(picam2.sensor_modes)
    
    print("\n=== Camera Properties ===")
    print("Camera ID:", picam2.camera_properties)
    
    # Get configuration
    config = picam2.create_preview_configuration()
    print("\n=== Camera Configuration ===")
    print(config)
    
    picam2.configure(config)
    picam2.start()
    
    try:
        print("\n=== Frame Data Analysis ===")
        # Capture and analyze a few frames
        for i in range(3):  # Look at 3 frames
            frame = picam2.capture_array()
            print(f"\nFrame {i+1}:")
            print("Shape:", frame.shape)
            print("Data type:", frame.dtype)
            print("Min value:", np.min(frame))
            print("Max value:", np.max(frame))
            print("Mean value:", np.mean(frame))
            print("Unique values:", len(np.unique(frame)))
            print("First few values:", frame.flatten()[:10])
            
    except Exception as e:
        print(f"\nError occurred: {str(e)}")
    finally:
        picam2.stop()

if __name__ == "__main__":
    main()
