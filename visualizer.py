"""
Sequential depth profile analyzer:
1. Camera preview window with live feed
2. Press SPACE to capture frame
3. Interactive graph opens for manual labeling
4. Save annotated results
"""

import cv2
import numpy as np
import pyrealsense2 as rs
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.widgets import Button, RadioButtons

# Configuration
DEPTH_WIDTH = 640
DEPTH_HEIGHT = 480
FPS = 30

class SequentialDepthProfiler:
    def __init__(self):
        self.pipeline = None
        self.depth_scale = None
        self.align = None
        self.spatial = None
        self.temporal = None
        
        # Captured data
        self.captured_depth = None
        self.captured_color = None
        self.depth_profile = None
        self.row_indices = None
        self.valid_mask = None
        self.middle_col = DEPTH_WIDTH // 2
        
        # Labeling data
        self.segments = []
        self.selecting = False
        self.start_y = None
        self.current_rect = None
        self.current_label = 'Linear'
        
        self.label_colors = {
            'Linear': 'blue',
            'Vertical': 'green',
            'Sudden': 'red'
        }
        
    def start_camera(self):
        """Initialize RealSense camera"""
        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.depth, DEPTH_WIDTH, DEPTH_HEIGHT, rs.format.z16, FPS)
        config.enable_stream(rs.stream.color, DEPTH_WIDTH, DEPTH_HEIGHT, rs.format.bgr8, FPS)
        
        profile = self.pipeline.start(config)
        
        device = profile.get_device()
        depth_sensor = device.first_depth_sensor()
        self.depth_scale = depth_sensor.get_depth_scale()
        depth_sensor.set_option(rs.option.laser_power, 150)
        
        self.align = rs.align(rs.stream.color)
        self.spatial = rs.spatial_filter()
        self.temporal = rs.temporal_filter()
        
        print("Camera started successfully")
        
    def stop_camera(self):
        """Stop RealSense camera"""
        if self.pipeline:
            self.pipeline.stop()
            print("Camera stopped")
            
    def camera_preview_loop(self):
        """Show live camera preview until SPACE is pressed to capture"""
        print("\n" + "="*60)
        print("CAMERA PREVIEW MODE")
        print("="*60)
        print("Position camera to show different surfaces:")
        print("  - Flat ground (gradual depth increase)")
        print("  - Vertical walls/furniture (constant depth)")
        print("  - Object edges (sudden depth changes)")
        print("\nControls:")
        print("  SPACE - Capture frame and proceed to labeling")
        print("  Q     - Quit")
        print("="*60 + "\n")
        
        frame_count = 0
        
        while True:
            frames = self.pipeline.wait_for_frames()
            aligned_frames = self.align.process(frames)
            depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()
            
            if not depth_frame or not color_frame:
                continue
            
            # Apply filters
            depth_frame_filtered = self.spatial.process(depth_frame)
            depth_frame_filtered = self.temporal.process(depth_frame_filtered)
            
            # Convert to images
            color_image = np.asanyarray(color_frame.get_data())
            depth_data = np.asanyarray(depth_frame_filtered.get_data()).astype(np.float32)
            depth_data_m = depth_data * self.depth_scale
            
            # Create display image
            display_image = color_image.copy()
            
            # Draw middle column line
            cv2.line(display_image, (self.middle_col, 0), 
                    (self.middle_col, DEPTH_HEIGHT), (0, 255, 0), 2)
            
            # Add text instructions
            cv2.putText(display_image, "LIVE PREVIEW - Position Camera", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(display_image, "Green line = sampled column", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(display_image, "Press SPACE to capture", (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(display_image, "Press Q to quit", (10, 120),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Show depth info at cursor column
            depth_value = depth_data_m[DEPTH_HEIGHT // 2, self.middle_col]
            cv2.putText(display_image, f"Center depth: {depth_value:.2f}m", (10, 150),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            
            cv2.imshow('RealSense Camera Preview', display_image)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord(' '):  # SPACE pressed
                print("\nCapturing frame...")
                # Capture current frame
                self.captured_depth = depth_data_m.copy()
                self.captured_color = color_image.copy()
                
                # Extract middle column profile
                self.depth_profile = self.captured_depth[:, self.middle_col]
                self.row_indices = np.arange(len(self.depth_profile))
                self.valid_mask = (self.depth_profile > 0.1) & (self.depth_profile < 8.0)
                
                print("Frame captured!")
                print(f"Valid depth readings: {np.sum(self.valid_mask)}/{len(self.depth_profile)}")
                break
                
            elif key == ord('q'):
                print("Exiting...")
                return False
        
        cv2.destroyAllWindows()
        return True
        
    def on_press(self, event):
        """Mouse press - start selection"""
        if event.inaxes != self.ax1:
            return
        self.selecting = True
        self.start_y = event.ydata
        
    def on_motion(self, event):
        """Mouse motion - show selection"""
        if not self.selecting or event.inaxes != self.ax1:
            return
        
        if self.current_rect:
            self.current_rect.remove()
        
        y_min = min(self.start_y, event.ydata)
        y_max = max(self.start_y, event.ydata)
        height = y_max - y_min
        
        x_min, x_max = self.ax1.get_xlim()
        width = x_max - x_min
        
        color = self.label_colors[self.current_label]
        self.current_rect = Rectangle((x_min, y_min), width, height, 
                                     alpha=0.3, facecolor=color, edgecolor=color, linewidth=2)
        self.ax1.add_patch(self.current_rect)
        self.fig.canvas.draw_idle()
        
    def on_release(self, event):
        """Mouse release - finalize selection"""
        if not self.selecting or event.inaxes != self.ax1:
            self.selecting = False
            return
        
        self.selecting = False
        
        if self.start_y is None or event.ydata is None:
            return
        
        start_row = int(min(self.start_y, event.ydata))
        end_row = int(max(self.start_y, event.ydata))
        
        start_row = max(0, min(start_row, len(self.depth_profile) - 1))
        end_row = max(0, min(end_row, len(self.depth_profile) - 1))
        
        if start_row >= end_row:
            return
        
        color = self.label_colors[self.current_label]
        self.segments.append((start_row, end_row, self.current_label, color))
        
        print(f"Added segment: rows {start_row}-{end_row}, label: {self.current_label}")
        
        if self.current_rect:
            self.current_rect.remove()
            self.current_rect = None
        
        self.draw_profile()
        
    def on_radio_clicked(self, label):
        """Radio button selection"""
        self.current_label = label
        print(f"Selected label: {self.current_label}")
        
    def clear_segments(self, event):
        """Clear all segments"""
        self.segments = []
        print("Cleared all segments")
        self.draw_profile()
        
    def save_plot(self, event):
        """Save the plot"""
        import time
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        
        # Save PNG
        png_filename = f'depth_profile_labeled_{timestamp}.png'
        self.fig.savefig(png_filename, dpi=300, bbox_inches='tight')
        print(f"\nSaved: {png_filename}")
        
        # Save PDF
        pdf_filename = f'depth_profile_labeled_{timestamp}.pdf'
        self.fig.savefig(pdf_filename, dpi=300, bbox_inches='tight', format='pdf')
        print(f"Saved: {pdf_filename}")
        
        # Save raw camera image
        img_filename = f'camera_view_{timestamp}.png'
        cv2.imwrite(img_filename, self.captured_color)
        print(f"Saved: {img_filename}")
        
        # Print report
        print("\n" + "="*60)
        print("DEPTH PROFILE ANALYSIS REPORT")
        print("="*60)
        
        valid_depths = self.depth_profile[self.valid_mask]
        print(f"Depth Statistics:")
        print(f"  Mean: {np.mean(valid_depths):.3f} m")
        print(f"  Std Dev: {np.std(valid_depths):.3f} m")
        print(f"  Min: {np.min(valid_depths):.3f} m")
        print(f"  Max: {np.max(valid_depths):.3f} m")
        print(f"  Range: {np.ptp(valid_depths):.3f} m")
        
        print(f"\nLabeled Segments: {len(self.segments)}")
        for i, (start, end, label, _) in enumerate(self.segments, 1):
            seg_depths = self.depth_profile[start:end+1]
            seg_valid = seg_depths[(seg_depths > 0.1) & (seg_depths < 8.0)]
            if len(seg_valid) > 0:
                print(f"  {i}. {label:8s} (rows {start:3d}-{end:3d}): "
                      f"depth {np.mean(seg_valid):.2f}±{np.std(seg_valid):.2f}m")
        print("="*60 + "\n")
        
    def draw_profile(self):
        """Draw depth profile with labels"""
        self.ax1.clear()
        
        valid_rows = self.row_indices[self.valid_mask]
        valid_depths = self.depth_profile[self.valid_mask]
        
        # Draw main black line
        self.ax1.plot(valid_depths, valid_rows, 'k-', linewidth=2.5, label='Depth profile')
        
        # Draw labeled segments
        for start_row, end_row, label, color in self.segments:
            segment_mask = (self.row_indices >= start_row) & (self.row_indices <= end_row) & self.valid_mask
            segment_rows = self.row_indices[segment_mask]
            segment_depths = self.depth_profile[segment_mask]
            
            if len(segment_rows) > 0:
                self.ax1.plot(segment_depths, segment_rows, color=color, 
                            linewidth=5, alpha=0.6, label=f'{label} ({start_row}-{end_row})')
        
        self.ax1.set_xlabel('Depth (meters)', fontsize=13, fontweight='bold')
        self.ax1.set_ylabel('Vertical Position (pixels, 0=top, 480=bottom)', 
                           fontsize=13, fontweight='bold')
        self.ax1.set_title('Depth Profile - Manual Segment Labeling\n(Drag vertically to select regions)', 
                          fontsize=14, fontweight='bold')
        self.ax1.grid(True, alpha=0.3, linestyle='--')
        self.ax1.invert_yaxis()
        
        if self.segments:
            self.ax1.legend(loc='best', fontsize=9)
        
        # Statistics box
        stats_text = f'Statistics:\n'
        stats_text += f'Mean: {np.mean(valid_depths):.2f}m\n'
        stats_text += f'Std: {np.std(valid_depths):.2f}m\n'
        stats_text += f'Range: {np.ptp(valid_depths):.2f}m\n'
        stats_text += f'Segments: {len(self.segments)}'
        self.ax1.text(0.02, 0.98, stats_text, transform=self.ax1.transAxes,
                     fontsize=9, verticalalignment='top',
                     bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
        self.fig.canvas.draw_idle()
        
    def interactive_labeling(self):
        """Open interactive matplotlib window for labeling"""
        print("\n" + "="*60)
        print("INTERACTIVE LABELING MODE")
        print("="*60)
        print("Instructions:")
        print("  1. Select label (Linear/Vertical/Sudden) from left panel")
        print("  2. Click and drag on graph to select segment")
        print("  3. Release to apply label")
        print("  4. Repeat for different segments")
        print("  5. Click 'Save All' to export results")
        print("\nLabel Definitions:")
        print("  Linear   (Blue)  - Gradual depth increase (flat ground)")
        print("  Vertical (Green) - Constant depth (walls/furniture)")
        print("  Sudden   (Red)   - Abrupt depth jump (edges)")
        print("="*60 + "\n")
        
        # Create figure
        self.fig = plt.figure(figsize=(16, 7))
        
        # Main plot
        self.ax1 = plt.subplot(1, 2, 1)
        self.draw_profile()
        
        # Camera view
        self.ax2 = plt.subplot(1, 2, 2)
        color_rgb = cv2.cvtColor(self.captured_color, cv2.COLOR_BGR2RGB)
        annotated = color_rgb.copy()
        
        # Draw middle line
        cv2.line(annotated, (self.middle_col, 0), (self.middle_col, DEPTH_HEIGHT), (0, 255, 0), 3)
        cv2.putText(annotated, "Sampled Column", (self.middle_col + 10, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        self.ax2.imshow(annotated)
        self.ax2.set_title('Captured Camera View\n(Green line = sampled column)', 
                          fontsize=13, fontweight='bold')
        self.ax2.axis('off')
        
        # Radio buttons
        rax = plt.axes([0.02, 0.7, 0.12, 0.15])
        self.radio = RadioButtons(rax, ('Linear', 'Vertical', 'Sudden'), active=0)
        self.radio.on_clicked(self.on_radio_clicked)
        
        # Buttons
        clear_ax = plt.axes([0.02, 0.55, 0.12, 0.04])
        clear_button = Button(clear_ax, 'Clear All', color='lightcoral', hovercolor='red')
        clear_button.on_clicked(self.clear_segments)
        
        save_ax = plt.axes([0.02, 0.50, 0.12, 0.04])
        save_button = Button(save_ax, 'Save All', color='lightgreen', hovercolor='green')
        save_button.on_clicked(self.save_plot)
        
        # Connect events
        self.fig.canvas.mpl_connect('button_press_event', self.on_press)
        self.fig.canvas.mpl_connect('motion_notify_event', self.on_motion)
        self.fig.canvas.mpl_connect('button_release_event', self.on_release)
        
        plt.tight_layout(rect=[0.15, 0, 1, 1])
        plt.show()
        
    def run(self):
        """Main sequential workflow"""
        print("\n" + "="*60)
        print("SEQUENTIAL DEPTH PROFILE ANALYZER")
        print("="*60)
        print("Workflow:")
        print("  Step 1: Camera preview")
        print("  Step 2: Capture frame (press SPACE)")
        print("  Step 3: Interactive labeling")
        print("  Step 4: Save results")
        print("="*60)
        
        try:
            # Step 1: Start camera
            self.start_camera()
            
            # Step 2: Preview and capture
            if not self.camera_preview_loop():
                return
            
            # Step 3: Stop camera
            self.stop_camera()
            
            # Step 4: Interactive labeling
            self.interactive_labeling()
            
        except KeyboardInterrupt:
            print("\nInterrupted by user")
        except Exception as e:
            print(f"Error: {e}")
        finally:
            self.stop_camera()
            cv2.destroyAllWindows()
            plt.close('all')
            print("Program finished")

if __name__ == '__main__':
    profiler = SequentialDepthProfiler()
    profiler.run()
