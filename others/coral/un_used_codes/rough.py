import cv2
import numpy as np
import ArducamDepthCamera as ac

def main():
    print("Step 1: Starting program")
    
    try:
        print("Step 2: Creating ArducamCamera instance")
        cam = ac.ArducamCamera()
        print("Step 3: ArducamCamera instance created")
        
        print("Step 4: Attempting to open camera...")
        ret = cam.open(ac.Connection.CSI, index=0)
        print(f"Step 5: Camera open returned: {ret}")
        
        if ret != 0:
            print(f"Error: Failed to open camera, error code: {ret}")
            return
            
        print("Step 6: Camera opened successfully")
        print("Step 7: Attempting to start camera...")
        
        ret = cam.start(ac.FrameType.DEPTH)
        print(f"Step 8: Camera start returned: {ret}")
        
        if ret != 0:
            print(f"Error: Failed to start camera, error code: {ret}")
            cam.close()
            return
            
        print("Step 9: Camera started successfully")
        depth_range = cam.getControl(ac.Control.RANGE)
        print(f"Step 10: Depth range: {depth_range}")

        while True:
            print("Step 11: Requesting frame...")
            frame = cam.requestFrame(1000)
            
            if frame is None:
                print("Error: Failed to get frame")
                continue
                
            print("Step 12: Got frame successfully")
            if not isinstance(frame, ac.DepthData):
                print("Error: Invalid frame type")
                continue
            
            depth_data = frame.depth_data
            depth_normalized = (depth_data * (255.0 / depth_range)).astype(np.uint8)
            depth_colormap = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_JET)
            
            cv2.imshow("Depth Map", depth_colormap)
            cam.releaseFrame(frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except Exception as e:
        print(f"Error occurred: {str(e)}")
        print(f"Error type: {type(e)}")
        import traceback
        traceback.print_exc()
    finally:
        print("Step 13: Cleaning up...")
        try:
            cam.stop()
            cam.close()
        except:
            pass
        cv2.destroyAllWindows()
        print("Step 14: Program ended")

if __name__ == "__main__":
    print("Program starting from main")
    main()
