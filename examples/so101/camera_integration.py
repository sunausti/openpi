"""
Camera integration example for SO-101 with 3 cameras.

This module provides utilities for capturing and processing images from
the SO-101's three-camera setup: top, side, and wrist cameras.
"""

import cv2
import numpy as np
from typing import Dict, Optional, Tuple
import time


class SO101CameraSystem:
    """
    Camera system manager for SO-101's 3-camera setup.
    
    Cameras:
    - Top camera: Bird's eye view of workspace
    - Side camera: Side view of workspace
    - Wrist camera: End-effector mounted camera
    """
    
    def __init__(
        self,
        top_camera_id: int = 0,
        side_camera_id: int = 1,
        wrist_camera_id: int = 2,
        resolution: Tuple[int, int] = (640, 480),
        fps: int = 30,
    ):
        """
        Initialize the 3-camera system.
        
        Args:
            top_camera_id: Device ID for top camera
            side_camera_id: Device ID for side camera
            wrist_camera_id: Device ID for wrist camera
            resolution: Target resolution (width, height)
            fps: Target frames per second
        """
        self.resolution = resolution
        self.fps = fps
        
        print("Initializing SO-101 camera system...")
        
        # Initialize cameras
        self.top_camera = self._init_camera(top_camera_id, "top")
        self.side_camera = self._init_camera(side_camera_id, "side")
        self.wrist_camera = self._init_camera(wrist_camera_id, "wrist")
        
        print("All cameras initialized successfully!")
        
        # Warm up cameras
        self._warmup()
    
    def _init_camera(self, camera_id: int, name: str) -> cv2.VideoCapture:
        """Initialize a single camera."""
        print(f"  Initializing {name} camera (ID: {camera_id})...")
        
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open {name} camera (ID: {camera_id})")
        
        # Set properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resolution[1])
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        
        # Verify settings
        actual_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        actual_height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        actual_fps = cap.get(cv2.CAP_PROP_FPS)
        
        print(f"    Resolution: {int(actual_width)}x{int(actual_height)}")
        print(f"    FPS: {actual_fps}")
        
        return cap
    
    def _warmup(self, num_frames: int = 10):
        """Warm up cameras by capturing and discarding initial frames."""
        print("Warming up cameras...")
        for _ in range(num_frames):
            self.top_camera.read()
            self.side_camera.read()
            self.wrist_camera.read()
        print("Warmup complete!")
    
    def capture(self) -> Dict[str, np.ndarray]:
        """
        Capture synchronized frames from all three cameras.
        
        Returns:
            Dictionary with keys: 'top', 'side', 'wrist'
            Each value is an RGB image array (H, W, 3)
        """
        # Capture frames
        ret_top, top_frame = self.top_camera.read()
        ret_side, side_frame = self.side_camera.read()
        ret_wrist, wrist_frame = self.wrist_camera.read()
        
        # Check if all captures succeeded
        if not ret_top:
            raise RuntimeError("Failed to capture from top camera")
        if not ret_side:
            raise RuntimeError("Failed to capture from side camera")
        if not ret_wrist:
            raise RuntimeError("Failed to capture from wrist camera")
        
        # Convert BGR (OpenCV default) to RGB
        top_frame = cv2.cvtColor(top_frame, cv2.COLOR_BGR2RGB)
        side_frame = cv2.cvtColor(side_frame, cv2.COLOR_BGR2RGB)
        wrist_frame = cv2.cvtColor(wrist_frame, cv2.COLOR_BGR2RGB)
        
        return {
            "top": top_frame,
            "side": side_frame,
            "wrist": wrist_frame,
        }
    
    def capture_for_policy(self) -> Dict[str, np.ndarray]:
        """
        Capture frames in the format expected by SO-101 policy.
        
        Returns:
            Dictionary with keys matching policy input format:
            'observation/image_top', 'observation/image_side', 'observation/image_wrist'
        """
        frames = self.capture()
        
        return {
            "observation/image_top": frames["top"],
            "observation/image_side": frames["side"],
            "observation/image_wrist": frames["wrist"],
        }
    
    def display_preview(self, window_name: str = "SO-101 Cameras"):
        """
        Display a live preview of all three cameras.
        Press 'q' to quit.
        
        Args:
            window_name: Name of the preview window
        """
        print(f"Displaying camera preview. Press 'q' to quit.")
        
        while True:
            # Capture frames
            try:
                frames = self.capture()
            except RuntimeError as e:
                print(f"Error: {e}")
                break
            
            # Create combined view
            top_bgr = cv2.cvtColor(frames["top"], cv2.COLOR_RGB2BGR)
            side_bgr = cv2.cvtColor(frames["side"], cv2.COLOR_RGB2BGR)
            wrist_bgr = cv2.cvtColor(frames["wrist"], cv2.COLOR_RGB2BGR)
            
            # Resize for display if needed
            display_size = (320, 240)
            top_display = cv2.resize(top_bgr, display_size)
            side_display = cv2.resize(side_bgr, display_size)
            wrist_display = cv2.resize(wrist_bgr, display_size)
            
            # Add labels
            cv2.putText(top_display, "Top", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(side_display, "Side", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(wrist_display, "Wrist", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Stack images: top row has top and side, bottom row has wrist
            top_row = np.hstack([top_display, side_display])
            bottom_row = np.hstack([wrist_display, np.zeros_like(wrist_display)])
            combined = np.vstack([top_row, bottom_row])
            
            # Display
            cv2.imshow(window_name, combined)
            
            # Check for quit command
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cv2.destroyAllWindows()
        print("Preview closed.")
    
    def close(self):
        """Release camera resources."""
        print("Closing cameras...")
        self.top_camera.release()
        self.side_camera.release()
        self.wrist_camera.release()
        print("Cameras closed.")
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()


def test_camera_system():
    """Test the camera system."""
    print("=" * 60)
    print("SO-101 Camera System Test")
    print("=" * 60)
    
    try:
        # Initialize camera system
        with SO101CameraSystem(
            top_camera_id=0,
            side_camera_id=1,
            wrist_camera_id=2,
            resolution=(640, 480),
            fps=30,
        ) as cameras:
            
            # Test single capture
            print("\nTesting single capture...")
            frames = cameras.capture()
            print(f"  Top camera shape: {frames['top'].shape}")
            print(f"  Side camera shape: {frames['side'].shape}")
            print(f"  Wrist camera shape: {frames['wrist'].shape}")
            
            # Test policy format capture
            print("\nTesting policy format capture...")
            policy_frames = cameras.capture_for_policy()
            for key, frame in policy_frames.items():
                print(f"  {key}: {frame.shape}")
            
            # Display preview
            print("\nStarting camera preview...")
            cameras.display_preview()
    
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    test_camera_system()