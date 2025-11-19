import cv2
import numpy as np
from typing import Optional, Tuple, Dict

class PitchDetector:
    """
    Pitch detection class that can use a YOLO model to detect field boundaries
    and calculate homography matrix for accurate world coordinate mapping.
    """
    
    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize pitch detector.
        
        Args:
            model_path: Path to YOLO model for pitch detection (optional)
        """
        self.model = None
        self.model_path = ("./models/Pitch_Detection.pt")
        
        if model_path and model_path.endswith('.pt'):
            try:
                from ultralytics import YOLO
                self.model = YOLO(model_path)
                print(f"Pitch detection model loaded: {model_path}")
            except Exception as e:
                print(f"Warning: Could not load pitch detection model: {e}")
                self.model = None
    
    def detect_field_keypoints(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Detect field keypoints (corners, center circle, penalty areas) using model.
        
        Args:
            frame: Input video frame
            
        Returns:
            Array of keypoints in image coordinates, or None if detection fails
        """
        if self.model is None:
            return None
        
        try:
            results = self.model.predict(frame, conf=0.3, verbose=False)
            if len(results) == 0:
                return None
            
            # Extract keypoints from detection results
            # This assumes the model outputs field keypoints
            # Adjust based on your model's output format
            keypoints = []
            for result in results:
                if hasattr(result, 'keypoints') and result.keypoints is not None:
                    kp = result.keypoints.data.cpu().numpy()
                    if len(kp) > 0:
                        keypoints.append(kp[0])
            
            if len(keypoints) > 0:
                return np.array(keypoints, dtype=np.float32)
        except Exception as e:
            print(f"Error in pitch detection: {e}")
        
        return None
    
    def estimate_field_bounds_from_detection(self, frame: np.ndarray) -> Optional[Dict]:
        """
        Estimate field bounds using pitch detection model.
        
        Args:
            frame: Input video frame
            
        Returns:
            Dictionary with field bounds, or None if detection fails
        """
        keypoints = self.detect_field_keypoints(frame)
        
        if keypoints is None or len(keypoints) < 4:
            return None
        
        # Find bounding box of detected field
        x_coords = keypoints[:, 0] if len(keypoints.shape) > 1 else keypoints[0]
        y_coords = keypoints[:, 1] if len(keypoints.shape) > 1 else keypoints[1]
        
        if len(keypoints.shape) == 1:
            # Single keypoint case - use frame bounds with margin
            height, width = frame.shape[:2]
            return {
                'top': int(height * 0.05),
                'bottom': int(height * 0.95),
                'left': int(width * 0.025),
                'right': int(width * 0.975),
                'width': int(width * 0.95),
                'height': int(height * 0.9)
            }
        
        # Calculate bounds from keypoints
        x_min, x_max = float(np.min(x_coords)), float(np.max(x_coords))
        y_min, y_max = float(np.min(y_coords)), float(np.max(y_coords))
        
        # Add small margin
        margin_x = (x_max - x_min) * 0.05
        margin_y = (y_max - y_min) * 0.05
        
        return {
            'top': max(0, int(y_min - margin_y)),
            'bottom': min(frame.shape[0], int(y_max + margin_y)),
            'left': max(0, int(x_min - margin_x)),
            'right': min(frame.shape[1], int(x_max + margin_x)),
            'width': int(x_max - x_min + 2 * margin_x),
            'height': int(y_max - y_min + 2 * margin_y)
        }
    
    def calculate_homography(self, frame: np.ndarray, 
                            field_keypoints: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        """
        Calculate homography matrix from image to world coordinates.
        
        Args:
            frame: Input video frame
            field_keypoints: Detected field keypoints (optional)
            
        Returns:
            3x3 homography matrix, or None if calculation fails
        """
        if field_keypoints is None:
            field_keypoints = self.detect_field_keypoints(frame)
        
        if field_keypoints is None or len(field_keypoints) < 4:
            return None
        
        # Standard soccer field dimensions (in meters)
        # Full field: 105m x 68m (FIFA standard)
        field_length = 105.0
        field_width = 68.0
        
        # Define world coordinates for field corners
        # Assuming top-down view: (0,0) is top-left, (105, 68) is bottom-right
        world_points = np.array([
            [0, 0],              # Top-left
            [field_length, 0],   # Top-right
            [field_length, field_width],  # Bottom-right
            [0, field_width]     # Bottom-left
        ], dtype=np.float32)
        
        # Map detected keypoints to world coordinates
        # This is a simplified version - you may need to match keypoints
        # based on your model's output format
        if len(field_keypoints) >= 4:
            # Sort keypoints to match world coordinates
            # Top-left: min x, min y
            # Top-right: max x, min y
            # Bottom-right: max x, max y
            # Bottom-left: min x, max y
            
            img_points = field_keypoints[:4].reshape(4, 2)
            
            # Sort points
            x_sorted = np.argsort(img_points[:, 0])
            y_sorted = np.argsort(img_points[:, 1])
            
            # Create ordered points
            ordered_img_points = np.array([
                img_points[np.intersect1d(np.where(img_points[:, 1] == img_points[y_sorted[0], 1])[0], 
                                         np.where(img_points[:, 0] == img_points[x_sorted[0], 0])[0])[0]],  # Top-left
                img_points[np.intersect1d(np.where(img_points[:, 1] == img_points[y_sorted[0], 1])[0],
                                         np.where(img_points[:, 0] == img_points[x_sorted[-1], 0])[0])[0]],  # Top-right
                img_points[np.intersect1d(np.where(img_points[:, 1] == img_points[y_sorted[-1], 1])[0],
                                         np.where(img_points[:, 0] == img_points[x_sorted[-1], 0])[0])[0]],  # Bottom-right
                img_points[np.intersect1d(np.where(img_points[:, 1] == img_points[y_sorted[-1], 1])[0],
                                         np.where(img_points[:, 0] == img_points[x_sorted[0], 0])[0])[0]]   # Bottom-left
            ]).reshape(4, 2)
            
            try:
                H, _ = cv2.findHomography(ordered_img_points, world_points, 
                                         cv2.RANSAC, 5.0)
                return H
            except Exception as e:
                print(f"Error calculating homography: {e}")
        
        return None
    
    def get_field_bounds(self, frame: np.ndarray) -> Dict:
        """
        Get field bounds using detection if available, otherwise use estimation.
        
        Args:
            frame: Input video frame
            
        Returns:
            Dictionary with field bounds
        """
        if self.model is not None:
            bounds = self.estimate_field_bounds_from_detection(frame)
            if bounds is not None:
                return bounds
        
        # Fallback to simple estimation
        height, width = frame.shape[:2]
        margin_top = int(height * 0.05)
        margin_bottom = int(height * 0.05)
        margin_left = int(width * 0.025)
        margin_right = int(width * 0.025)
        
        return {
            'top': margin_top,
            'bottom': height - margin_bottom,
            'left': margin_left,
            'right': width - margin_right,
            'width': width - margin_left - margin_right,
            'height': height - margin_top - margin_bottom
        }

