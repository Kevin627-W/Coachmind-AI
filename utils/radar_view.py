import cv2
import numpy as np
import os
from .bbox_utils import get_center_of_bbox
from .analytics import color_for_role, apply_homography # <--- ADDED IMPORT

# --- ADDED SCIPY IMPORT ---
try:
    from scipy.spatial import Voronoi
except ImportError:
    print("Warning: 'scipy' library not found. Voronoi diagrams will be disabled.")
    Voronoi = None
# --- END ADDED IMPORT ---


def estimate_field_bounds(frame_shape):
    """
    Estimate field boundaries from frame dimensions.
    Assumes the field takes up most of the frame with some margin.
    """
    height, width = frame_shape[:2]
    
    # Assume field takes up 90% of frame height and 95% of width
    # with some margin from edges
    margin_top = int(height * 0.05)
    margin_bottom = int(height * 0.05)
    margin_left = int(width * 0.025)
    margin_right = int(width * 0.025)
    
    field_top = margin_top
    field_bottom = height - margin_bottom
    field_left = margin_left
    field_right = width - margin_right
    
    return {
        'top': field_top,
        'bottom': field_bottom,
        'left': field_left,
        'right': field_right,
        'width': field_right - field_left,
        'height': field_bottom - field_top
    }

def pixel_to_field_coords(x, y, field_bounds):
    """
    Convert pixel coordinates to normalized field coordinates (0-1 range).
    """
    # Normalize x (0 = left, 1 = right)
    norm_x = (x - field_bounds['left']) / field_bounds['width']
    # Normalize y (0 = top, 1 = bottom)
    norm_y = (y - field_bounds['top']) / field_bounds['height']
    
    # Clamp to [0, 1]
    norm_x = max(0.0, min(1.0, norm_x))
    norm_y = max(0.0, min(1.0, norm_y))
    
    return norm_x, norm_y

def field_coords_to_radar(norm_x, norm_y, radar_size):
    """
    Convert normalized field coordinates to radar pixel coordinates.
    """
    radar_x = int(norm_x * radar_size[0])
    radar_y = int(norm_y * radar_size[1])
    return radar_x, radar_y

def world_coords_to_radar(world_x, world_y, radar_size, field_length=105.0, field_width=68.0):
    """
    Convert world coordinates (in meters) to radar pixel coordinates.
    
    Args:
        world_x: X coordinate in meters (0 to field_length)
        world_y: Y coordinate in meters (0 to field_width)
        radar_size: (width, height) of radar view
        field_length: Length of field in meters (default 105m)
        field_width: Width of field in meters (default 68m)
    
    Returns:
        (radar_x, radar_y) pixel coordinates
    """
    # Normalize world coordinates to [0, 1]
    norm_x = world_x / field_length
    norm_y = world_y / field_width
    
    # Clamp to [0, 1]
    norm_x = max(0.0, min(1.0, norm_x))
    norm_y = max(0.0, min(1.0, norm_y))
    
    # Convert to radar pixel coordinates
    radar_x = int(norm_x * radar_size[0])
    radar_y = int(norm_y * radar_size[1])
    return radar_x, radar_y

def load_pitch_image(radar_size):
    """
    Load and resize the pitch image to match radar size.
    """
    # Try to find pitch image in common locations
    pitch_paths = [
        'image/pitch.png',
        '../image/pitch.png',
        './image/pitch.png',
        os.path.join(os.path.dirname(__file__), '../image/pitch.png'),
        os.path.join(os.path.dirname(__file__), '../../image/pitch.png'),
    ]
    
    pitch_img = None
    for path in pitch_paths:
        if os.path.exists(path):
            pitch_img = cv2.imread(path)
            if pitch_img is not None:
                break
    
    if pitch_img is not None:
        # Resize to match radar size
        radar_w, radar_h = radar_size
        pitch_img = cv2.resize(pitch_img, (radar_w, radar_h), interpolation=cv2.INTER_AREA)
        return pitch_img
    
    # Fallback: draw field markings if image not found
    return draw_field_markings_fallback(radar_size)

def draw_field_markings_fallback(radar_size):
    """
    Draw soccer field markings on the radar view (fallback if image not available).
    """
    w, h = radar_size
    radar = np.zeros((h, w, 3), dtype=np.uint8)
    center_x, center_y = w // 2, h // 2
    
    # Field color (green)
    field_color = (34, 139, 34)  # Forest green
    line_color = (255, 255, 255)  # White
    
    # Fill field
    radar[:] = field_color
    
    # Center line
    cv2.line(radar, (0, center_y), (w, center_y), line_color, 2)
    
    # Center circle
    radius = min(w, h) // 6
    cv2.circle(radar, (center_x, center_y), radius, line_color, 2)
    cv2.circle(radar, (center_x, center_y), 3, line_color, -1)  # Center dot
    
    # Left penalty area
    penalty_width = w // 4
    penalty_height = h // 3
    cv2.rectangle(radar, (0, center_y - penalty_height // 2), 
                  (penalty_width, center_y + penalty_height // 2), line_color, 2)
    # Left goal area
    goal_width = w // 8
    goal_height = h // 5
    cv2.rectangle(radar, (0, center_y - goal_height // 2), 
                  (goal_width, center_y + goal_height // 2), line_color, 2)
    
    # Right penalty area
    cv2.rectangle(radar, (w - penalty_width, center_y - penalty_height // 2), 
                  (w, center_y + penalty_height // 2), line_color, 2)
    # Right goal area
    cv2.rectangle(radar, (w - goal_width, center_y - goal_height // 2), 
                  (w, center_y + goal_height // 2), line_color, 2)
    
    # Corner arcs (simplified as small circles)
    corner_radius = 10
    cv2.circle(radar, (0, 0), corner_radius, line_color, 2)
    cv2.circle(radar, (w, 0), corner_radius, line_color, 2)
    cv2.circle(radar, (0, h), corner_radius, line_color, 2)
    cv2.circle(radar, (w, h), corner_radius, line_color, 2)
    
    return radar

def create_radar_view(frame, tracks_frame, team_classifier, radar_size=(200, 150), 
                     position='bottom-right', pitch_detector=None):
    """
    Create a radar/minimap view showing player and ball positions.
    Uses pitch detection model's homography for accurate coordinate mapping when available.
    """
    if frame is None or frame.size == 0:
        return frame
    
    frame_h, frame_w = frame.shape[:2]
    radar_w, radar_h = radar_size
    
    # Load pitch image or create fallback
    radar = load_pitch_image((radar_w, radar_h))
    
    # Calculate homography from pitch detector if available
    H = None
    use_homography = False
    if pitch_detector is not None:
        H = pitch_detector.calculate_homography(frame)
        if H is not None:
            use_homography = True
    
    # Get field bounds - use pitch detector if available, otherwise estimate
    # (Still needed for fallback when homography fails)
    if pitch_detector is not None:
        field_bounds = pitch_detector.get_field_bounds(frame)
    else:
        field_bounds = estimate_field_bounds(frame.shape)
    
    # Draw players
    player_dict = tracks_frame.get('players', {})
    for track_id, player in player_dict.items():
        bbox = player.get('bbox', [])
        if len(bbox) < 4: continue
        
        x1, y1, x2, y2 = bbox
        margin = 50
        if x1 < -margin or y1 < -margin or x2 > frame_w + margin or y2 > frame_h + margin:
            continue
        
        x_center, y_center = get_center_of_bbox(bbox)
        foot_y = int(bbox[3])
        foot_pt = (x_center, foot_y)
        
        # Use homography if available, otherwise fall back to normalization
        if use_homography and H is not None:
            world_pt = apply_homography(foot_pt, H)
            if world_pt is not None:
                world_x, world_y = world_pt
                radar_x, radar_y = world_coords_to_radar(world_x, world_y, (radar_w, radar_h))
            else:
                # Homography failed for this point, skip
                continue
        else:
            # Fallback to normalization-based method
            norm_x, norm_y = pixel_to_field_coords(x_center, foot_y, field_bounds)
            radar_x, radar_y = field_coords_to_radar(norm_x, norm_y, (radar_w, radar_h))
        
        team_idx = team_classifier.get_team(track_id)
        is_goalkeeper = player.get('is_goalkeeper', False)
        
        if is_goalkeeper:
            # Use detected team color or fallback
            color = team_classifier.get_team_color(team_idx) if team_idx is not None else (0, 255, 255)
            # Make it slightly brighter
            color = tuple(min(255, c + 30) for c in color)
            cv2.circle(radar, (radar_x, radar_y), 5, color, -1)
            cv2.circle(radar, (radar_x, radar_y), 5, (0, 0, 0), 1)
        else:
            # Use detected team color or fallback
            color = team_classifier.get_team_color(team_idx) if team_idx is not None else (128, 128, 128)
            cv2.circle(radar, (radar_x, radar_y), 4, color, -1)
            cv2.circle(radar, (radar_x, radar_y), 4, (0, 0, 0), 1)
    
    # Draw referees
    referee_dict = tracks_frame.get('referees', {})
    for track_id, referee in referee_dict.items():
        bbox = referee.get('bbox', [])
        if len(bbox) < 4: continue
        
        x1, y1, x2, y2 = bbox
        margin = 50
        if x1 < -margin or y1 < -margin or x2 > frame_w + margin or y2 > frame_h + margin:
            continue
        
        x_center, y_center = get_center_of_bbox(bbox)
        foot_y = int(bbox[3])
        foot_pt = (x_center, foot_y)
        
        # Use homography if available, otherwise fall back to normalization
        if use_homography and H is not None:
            world_pt = apply_homography(foot_pt, H)
            if world_pt is not None:
                world_x, world_y = world_pt
                radar_x, radar_y = world_coords_to_radar(world_x, world_y, (radar_w, radar_h))
            else:
                # Homography failed for this point, skip
                continue
        else:
            # Fallback to normalization-based method
            norm_x, norm_y = pixel_to_field_coords(x_center, foot_y, field_bounds)
            radar_x, radar_y = field_coords_to_radar(norm_x, norm_y, (radar_w, radar_h))
        
        cv2.circle(radar, (radar_x, radar_y), 3, (0, 255, 255), -1)
        cv2.circle(radar, (radar_x, radar_y), 3, (0, 0, 0), 1)
    
    # Draw ball
    ball_dict = tracks_frame.get('ball', {})
    if 1 in ball_dict and 'bbox' in ball_dict[1]:
        bbox = ball_dict[1]['bbox']
        if len(bbox) >= 4:
            x1, y1, x2, y2 = bbox
            margin = 30
            if x1 >= -margin and y1 >= -margin and x2 <= frame_w + margin and y2 <= frame_h + margin:
                x_center, y_center = get_center_of_bbox(bbox)
                ball_y = int(bbox[1])
                ball_pt = (x_center, ball_y)
                
                # Use homography if available, otherwise fall back to normalization
                if use_homography and H is not None:
                    world_pt = apply_homography(ball_pt, H)
                    if world_pt is not None:
                        world_x, world_y = world_pt
                        radar_x, radar_y = world_coords_to_radar(world_x, world_y, (radar_w, radar_h))
                    else:
                        # Homography failed for this point, skip
                        pass
                else:
                    # Fallback to normalization-based method
                    norm_x, norm_y = pixel_to_field_coords(x_center, ball_y, field_bounds)
                    radar_x, radar_y = field_coords_to_radar(norm_x, norm_y, (radar_w, radar_h))
                
                cv2.circle(radar, (radar_x, radar_y), 3, (255, 255, 255), -1)
                cv2.circle(radar, (radar_x, radar_y), 3, (0, 0, 0), 1)
    
    # Add border around radar
    cv2.rectangle(radar, (0, 0), (radar_w - 1, radar_h - 1), (255, 255, 255), 2)
    
    # --- UPDATED POSITIONING LOGIC ---
    margin = 10
    if position == 'bottom-right':
        x_offset = frame_w - radar_w - margin
        y_offset = frame_h - radar_h - margin
    elif position == 'top-right':
        x_offset = frame_w - radar_w - margin
        y_offset = margin
    elif position == 'bottom-left':
        x_offset = margin
        y_offset = frame_h - radar_h - margin
    elif position == 'top-left':
        x_offset = margin
        y_offset = margin
    elif position == 'top-left-2': # New position for Voronoi
        x_offset = margin + radar_w + margin # Place right of top-left
        y_offset = margin
    elif position == 'top-right-2': # New position for Voronoi
        x_offset = frame_w - (radar_w * 2) - (margin * 2) # Place left of top-right
        y_offset = margin
    else: # Default
        x_offset = frame_w - radar_w - margin
        y_offset = frame_h - radar_h - margin
    
    # Overlay radar on frame
    frame[y_offset:y_offset+radar_h, x_offset:x_offset+radar_w] = radar
    
    return frame


# --- NEW VORONOI VIEW FUNCTION ---

def create_voronoi_view(frame, tracks_frame, team_classifier, radar_size=(200, 150),
                       position='bottom-left', pitch_detector=None):
    """
    Create a radar/minimap view showing a Voronoi diagram of player influence.
    """
    if Voronoi is None:
        print("Scipy not found, skipping Voronoi view.")
        return frame
    if frame is None or frame.size == 0:
        return frame
    
    frame_h, frame_w = frame.shape[:2]
    radar_w, radar_h = radar_size
    
    # Load pitch image or create fallback
    radar = load_pitch_image((radar_w, radar_h))
    overlay = radar.copy() # We'll draw polygons on this
    alpha = 0.4 # Transparency for polygons
    
    # Calculate homography from pitch detector if available
    H = None
    use_homography = False
    if pitch_detector is not None:
        H = pitch_detector.calculate_homography(frame)
        if H is not None:
            use_homography = True
    
    # Get field bounds - use pitch detector if available, otherwise estimate
    # (Still needed for fallback when homography fails)
    if pitch_detector is not None:
        field_bounds = pitch_detector.get_field_bounds(frame)
    else:
        field_bounds = estimate_field_bounds(frame.shape)
        
    # 1. Collect player positions in radar coordinates
    points = []
    player_dict = tracks_frame.get('players', {})
    
    for track_id, player in player_dict.items():
        bbox = player.get('bbox', [])
        if len(bbox) < 4: continue
        
        # Check if player is on screen
        x1, y1, x2, y2 = bbox
        margin = 50
        if x1 < -margin or y1 < -margin or x2 > frame_w + margin or y2 > frame_h + margin:
            continue
            
        # Get player foot position
        x_center, _ = get_center_of_bbox(bbox)
        foot_y = int(bbox[3])
        foot_pt = (x_center, foot_y)
        
        # Use homography if available, otherwise fall back to normalization
        if use_homography and H is not None:
            world_pt = apply_homography(foot_pt, H)
            if world_pt is not None:
                world_x, world_y = world_pt
                radar_x, radar_y = world_coords_to_radar(world_x, world_y, (radar_w, radar_h))
            else:
                # Homography failed for this point, skip
                continue
        else:
            # Fallback to normalization-based method
            norm_x, norm_y = pixel_to_field_coords(x_center, foot_y, field_bounds)
            radar_x, radar_y = field_coords_to_radar(norm_x, norm_y, (radar_w, radar_h))
        
        points.append((track_id, (radar_x, radar_y)))

    if len(points) < 2: # Need at least 2 players
        # Still, draw the radar border and paste
        cv2.rectangle(radar, (0, 0), (radar_w - 1, radar_h - 1), (255, 255, 255), 2)
        # (Positioning logic will run at the end)
        pass
    else:
        # 2. Add dummy points (corners of radar)
        dummy_points_data = [
            (None, (0, 0)),
            (None, (radar_w, 0)),
            (None, (radar_w, radar_h)),
            (None, (0, radar_h))
        ]
        all_points = points + dummy_points_data
        all_coords = [p[1] for p in all_points]

        # 3. Compute Voronoi
        try:
            vor = Voronoi(all_coords)
        except Exception:
            return frame # Voronoi failed, just return original frame

        # 4. Draw polygons
        for i, (track_id, _) in enumerate(points): # Only loop real players
            region_idx = vor.point_region[i]
            region_vertices_indices = vor.regions[region_idx]
            
            if -1 in region_vertices_indices: continue # Invalid region
                
            polygon = [vor.vertices[v_idx] for v_idx in region_vertices_indices]
            polygon = np.array(polygon, dtype=np.int32)
            
            # Get team color
            team_idx = team_classifier.get_team(track_id)
            color = color_for_role('player', team_idx, team_classifier)
            
            # Draw filled polygon on the overlay
            cv2.fillPoly(overlay, [polygon], color)

    # Blend the overlay with the radar image
    cv2.addWeighted(overlay, alpha, radar, 1 - alpha, 0, radar)

   

    # Add border around radar
    cv2.rectangle(radar, (0, 0), (radar_w - 1, radar_h - 1), (255, 255, 255), 2)
    
    # --- UPDATED POSITIONING LOGIC ---
    margin = 10
    if position == 'bottom-right':
        x_offset = frame_w - radar_w - margin
        y_offset = frame_h - radar_h - margin
    elif position == 'top-right':
        x_offset = frame_w - radar_w - margin
        y_offset = margin
    elif position == 'bottom-left':
        x_offset = margin
        y_offset = frame_h - radar_h - margin
    elif position == 'top-left':
        x_offset = margin
        y_offset = margin
    elif position == 'top-left-2': # New position
        x_offset = margin + radar_w + margin # Place right of top-left
        y_offset = margin
    elif position == 'top-right-2': # New position
        x_offset = frame_w - (radar_w * 2) - (margin * 2) # Place left of top-right
        y_offset = margin
    else: # Default
        x_offset = frame_w - radar_w - margin
        y_offset = frame_h - radar_h - margin
    
    # Overlay radar on frame
    frame[y_offset:y_offset+radar_h, x_offset:x_offset+radar_w] = radar
    
    return frame