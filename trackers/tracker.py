from ultralytics import YOLO
import supervision as sv
import pickle
import os
import numpy as np
import pandas as pd
import sys
import cv2


sys.path.append ("./")
from utils import get_center_of_bbox, get_bbox_width, create_radar_view
from utils.analytics import (
    TeamClassifier,
    Kinematics,
    PossessionTracker,
    extract_player_feature_hsv,
    color_for_role,
    apply_homography,
)

model_path = ("./models/Player_Detection.pt")
class Tracker:
    def __init__(self, model_path, pitch_model_path=None):
        self.model = YOLO(model_path)
        self.tracker = sv.ByteTrack()
        # Initialize pitch detector if model path provided
        self.pitch_detector = None
        if pitch_model_path:
            from utils.pitch_detection import PitchDetector
            self.pitch_detector = PitchDetector(pitch_model_path)

    def interpolate_ball_positions(self, ball_positions):
        ball_positions = [x.get(1, {}).get('bbox',[]) for x in ball_positions]
        df_ball_positions = pd.DataFrame(ball_positions, columns = ['x1','y1','x2','y2'])
        
        # Interpolate missing values
        df_ball_positions = df_ball_positions.interpolate()
        df_ball_positions = df_ball_positions.bfill()
         

        ball_positions = [{1: {"bbox":x}}for x in df_ball_positions.to_numpy().tolist()]

        return ball_positions

    def detect_frames(self, frames):
        """
        Optimized frame detection with better performance
        
        Optimizations applied:
        - Increased confidence threshold (0.35) for fewer false positives
        - Reduced input size (640px) for faster processing
        - Smaller batch size (10) optimized for CPU
        - Suppressed verbose output
        
        Expected: 2-3x faster than original (conf=0.1, full resolution)
        """
        batch_size = 10  # Optimized for CPU
        detections = []
        
        for i in range(0, len(frames), batch_size):
            detections_batch = self.model.predict(
                frames[i:i+batch_size], 
                conf=0.35,      # Increased from 0.1 for fewer false positives
                imgsz=640,      # Reduced from default 1280 for speed
                verbose=False   # Suppress output logs
            )
            detections += detections_batch

        return detections
    
    def get_object_tracks(self,frames, read_from_stub=False, stub_path=None):

        if read_from_stub and stub_path is not None and os.path.exists(stub_path):
            with open(stub_path, "rb") as f:
                tracks = pickle.load(f)
            return tracks

        detections = self.detect_frames(frames)

        tracks={
            "players":[],
            "referees":[],
            "ball":[]
        }
        
        # Track goalkeeper IDs across frames
        goalkeeper_track_ids = set()

        for frame_num, detection in enumerate(detections):
            cls_names = detection.names
            cls_names_inv = {v:k for k,v in cls_names.items()}
            print(cls_names)

            #Convert to supervision detections format
            detection_supervision = sv.Detections.from_ultralytics(detection)

            # Store original class info before converting goalkeeper to player
            original_classes = {}
            for object_ind, class_id in enumerate(detection_supervision.class_id):
                if cls_names[class_id] == "goalkeeper":
                    original_classes[object_ind] = "goalkeeper"
                    detection_supervision.class_id[object_ind] = cls_names_inv["player"]

            # Track Objects
            detection_with_tracks = self.tracker.update_with_detections(detection_supervision)

            tracks["players"].append({})
            tracks["referees"].append({})
            tracks["ball"].append(None)

            # Create mapping from bbox to original class before tracking
            bbox_to_original_class = {}
            for orig_idx, orig_det in enumerate(detection_supervision):
                orig_bbox = orig_det[0].tolist()
                orig_cls_id = orig_det[3]
                # Use bbox as key (rounded to avoid float precision issues)
                bbox_key = tuple(int(x) for x in orig_bbox)
                if orig_idx in original_classes:
                    bbox_to_original_class[bbox_key] = original_classes[orig_idx]
                elif cls_names[orig_cls_id] == "goalkeeper":
                    bbox_to_original_class[bbox_key] = "goalkeeper"
            
            for frame_detection in detection_with_tracks:
                bbox = frame_detection[0].tolist()
                cls_id = frame_detection[3]
                track_id = frame_detection[4]
                # Get confidence score (frame_detection[2] contains confidence)
                confidence = float(frame_detection[2]) if len(frame_detection) > 2 else 0.0

                if cls_id == cls_names_inv["player"]:
                    # Check if this was originally a goalkeeper by comparing bbox
                    is_goalkeeper = False
                    bbox_key = tuple(int(x) for x in bbox)
                    # Try exact match first
                    if bbox_key in bbox_to_original_class:
                        is_goalkeeper = bbox_to_original_class[bbox_key] == "goalkeeper"
                    else:
                        # Try approximate match (within 5 pixels)
                        for key, orig_class in bbox_to_original_class.items():
                            if orig_class == "goalkeeper":
                                if all(abs(bbox[i] - key[i]) < 5 for i in range(4)):
                                    is_goalkeeper = True
                                    break
                    
                    # If detected as goalkeeper, add to persistent set
                    if is_goalkeeper:
                        goalkeeper_track_ids.add(track_id)
                    
                    # Also check if track_id was previously identified as goalkeeper
                    is_goalkeeper = track_id in goalkeeper_track_ids
                    
                    tracks["players"][frame_num][track_id] = {
                        "bbox": bbox,
                        "is_goalkeeper": is_goalkeeper,
                        "confidence": confidence
                    }

                if cls_id == cls_names_inv["referee"]:
                    tracks["referees"][frame_num][track_id] = {
                        "bbox": bbox,
                        "confidence": confidence
                    }

            # Process ball detections (not tracked by ByteTrack)
            # Extract confidence from detection_supervision properly
            print(f"\n🔍 DEBUG Frame {frame_num}: Processing {len(detection_supervision)} detections")
            print(f"   cls_names_inv: {cls_names_inv}")
            print(f"   Ball class ID should be: {cls_names_inv.get('ball', 'NOT FOUND')}")
            
            for idx in range(len(detection_supervision)):
                bbox = detection_supervision.xyxy[idx].tolist()
                cls_id = detection_supervision.class_id[idx]
                cls_name = cls_names.get(cls_id, "unknown")
                # Get confidence from the confidence array
                confidence = float(detection_supervision.confidence[idx]) if detection_supervision.confidence is not None else 0.0
                
                print(f"   Detection {idx}: class_id={cls_id} ({cls_name}), confidence={confidence:.4f}, bbox={bbox[:2]}")

                if cls_id == cls_names_inv["ball"]:
                    print(f"   ⚽ BALL DETECTED! Frame {frame_num}, Confidence: {confidence:.4f}")
                    tracks["ball"][frame_num] = {
                        "bbox": bbox,
                        "confidence": confidence
                    }
                    print(f"   ✅ Ball stored in tracks: {tracks['ball'][frame_num]}")

        if stub_path is not None:
            with open(stub_path, "wb") as f:
                pickle.dump(tracks, f)        
           
        
        return tracks

    def draw_ellipse(self, frame, bbox, color, track_id=None):
        y2 = int(bbox[3])

        x_center, _ = get_center_of_bbox(bbox)
        width = get_bbox_width(bbox)

        cv2.ellipse(
            frame,
            center=(x_center, y2),
            axes=(int(width), int(0.35*width)),
            angle=0.0,
            startAngle=-    45,
            endAngle=235,
            color=color,
            thickness=2,
            lineType=cv2.LINE_4,

        )

        rectangle_width = 40
        rectangle_height = 20   
        x1_rect = x_center - rectangle_width // 2
        x2_rect = x_center + rectangle_width // 2
        y1_rect = (y2 - rectangle_height//2) + 15
        y2_rect = (y2 + rectangle_height//2) + 15

        if track_id is not None:
            cv2.rectangle(
                frame,
                (int(x1_rect), int(y1_rect)),
                (int(x2_rect), int(y2_rect)),
                color,
                cv2.FILLED)

            x1_text = x1_rect + 12
            if track_id > 99:
                x1_text -= 10

            # Smaller, more modern font for player ID
            cv2.putText(
                frame,
                f"{track_id}",
                (int(x1_text), int(y1_rect + 15)),
                cv2.FONT_HERSHEY_DUPLEX,  # More modern font
                0.4,  # Smaller size
                (0,0,0),
                1  # Thinner stroke
            )
            
        return frame
    
    def draw_triangle(self, frame, bbox, color):
        y = int(bbox[1])
        x,_ = get_center_of_bbox(bbox)  

        # Smaller triangle size (reduced from 10/20 to 6/12)
        triangle_points = np.array([
            [x, y],
            [x-6, y-12],
            [x+6, y-12]
        ])

        cv2.drawContours(frame, [triangle_points], 0, color, cv2.FILLED)
        cv2.drawContours(frame, [triangle_points], 0, (0,0,0), 1)

        return frame
    
    def draw_annotations(self, video_frames, tracks, output_writer=None):
        """
        Draw annotations on video frames.
        If output_writer is provided (cv2.VideoWriter), frames are written directly to file.
        Otherwise, returns list of frames (memory-intensive for long videos).
        """
        output_video_frames = [] if output_writer is None else None
        fps_assumed = 24
        team_cls = TeamClassifier()
        kin = Kinematics(fps=fps_assumed)
        pos = PossessionTracker(fps=fps_assumed)
        
        # Initialize homography - will be calculated per-frame if pitch detector available
        H = None
        if self.pitch_detector and len(video_frames) > 0:
            # Calculate homography from first frame
            H = self.pitch_detector.calculate_homography(video_frames[0])
            if H is not None:
                print("Homography matrix calculated from pitch detection")
        
        kmeans_fitted = False
        
        # --- NEW LOGIC FOR SINGLE IMAGE WARM-UP ---
        if len(video_frames) == 1:
            print("Single image mode: Attempting immediate team classification.")
            player_samples = []
            # Get data for the *only* frame (frame 0)
            frame = video_frames[0]
            player_dict = tracks["players"][0]
            
            # Loop through players in frame 0 just to get samples
            for track_id, player in player_dict.items():
                bbox = player["bbox"]
                hsv = extract_player_feature_hsv(frame, bbox)
                if hsv is not None:
                    player_samples.append(hsv)
            
            # Try to fit based on this single frame's samples
            if len(player_samples) > 1: # Need at least 2 players to cluster
                kmeans_fitted = team_cls.warmup_fit(player_samples)
                if kmeans_fitted:
                    print(f"Team classification fitted from single frame with {len(player_samples)} samples")
                else:
                    print("Fitting from single frame failed (not enough valid samples).")
            else:
                print("Not enough players in single frame to attempt team classification.")
        # --- END OF NEW LOGIC ---

        # Track which track_ids are goalkeepers (based on first detection)
        goalkeeper_track_ids = set()

        for frame_num, frame in enumerate(video_frames):
            # Memory-efficient frame copying
            try:
                # Standard copy
                frame = frame.copy()
            except (MemoryError, Exception) as e:
                # ... (existing memory error handling) ...
                if "Memory" in str(type(e).__name__) or "memory" in str(e).lower():
                    try:
                        frame = np.array(frame, order='C', dtype=np.uint8, copy=True)
                    except Exception:
                        print(f"Warning: Frame {frame_num} - using in-place modification to save memory")
                        frame = np.ascontiguousarray(frame, dtype=np.uint8)
                else:
                    raise

            player_dict = tracks["players"][frame_num]
            ball_dict = tracks["ball"][frame_num]
            referee_dict = tracks["referees"][frame_num]

            # Only collect samples if we are in video mode and not yet fitted
            if len(video_frames) > 1 and not kmeans_fitted:
                player_samples = [] # Initialize list for video sample collection
            
            players_world_pts = []
            ball_world_pt = None

            # Players (includes converted goalkeepers)
            for track_id, player in player_dict.items():
                bbox = player["bbox"]
                
                # Check if this is a goalkeeper
                is_goalkeeper = player.get("is_goalkeeper", False)
                if is_goalkeeper:
                    goalkeeper_track_ids.add(track_id)
                is_goalkeeper = track_id in goalkeeper_track_ids
                
                hsv = extract_player_feature_hsv(frame, bbox)
                
                # --- MODIFIED SAMPLE COLLECTION (for Video Mode) ---
                if len(video_frames) > 1 and not kmeans_fitted and hsv is not None:
                    player_samples.append(hsv)
                # --- END MODIFICATION ---

                team_cls.update_tracker(track_id, hsv)

                x1, y1, x2, y2 = bbox
                foot = ((x1 + x2) / 2.0, y2)
                world = apply_homography(foot, H) if H is not None else None
                kin.update(track_id, foot, H=H)
                # Add to players_world_pts for possession tracking
                if world is not None:
                    players_world_pts.append((track_id, world))
                elif H is None:
                    # Use pixel coordinates if no homography
                    players_world_pts.append((track_id, foot))

                # Get team index for color
                team_idx = team_cls.get_team(track_id)
                
                # Pass team_classifier to use detected jersey colors
                if is_goalkeeper:
                    color = color_for_role('goalkeeper', team_idx, team_classifier=team_cls)
                else:
                    color = color_for_role('player', team_idx, team_classifier=team_cls)
                
                frame = self.draw_ellipse(frame, bbox, color, track_id)

                # Speed/Distance text and label (ONLY FOR VIDEOS)
                if len(video_frames) > 1:  # Only show for video, not single image
                    speed_kmh = kin.get_speed_kmh(track_id)
                    dist_m = kin.get_distance_m(track_id)
                    y2 = int(bbox[3])
                    x_center, _ = get_center_of_bbox(bbox)
                    
                    # Draw speed/distance with modern font
                    cv2.putText(
                        frame,
                        f"{speed_kmh:.1f} km/h | {dist_m:.1f} m",
                        (int(x_center + 20), int(y2 + 20)),
                        cv2.FONT_HERSHEY_DUPLEX,  # Modern font
                        0.4,
                        (255, 255, 255),
                        1,
                    )
                
                # Draw label for goalkeeper (always show)
                if is_goalkeeper:
                    y2 = int(bbox[3])
                    x_center, _ = get_center_of_bbox(bbox)
                    cv2.putText(
                        frame,
                        "goalkeeper",
                        (int(x_center - 40), int(y2 + 40)),
                        cv2.FONT_HERSHEY_DUPLEX,  # Modern font
                        0.45,
                        (255, 255, 255),
                        1,
                    )

            # Referees
            for _, referee in referee_dict.items():
                bbox = referee["bbox"]
                frame = self.draw_ellipse(frame, bbox, color_for_role('referee', None))
                
                # ... (referee label) ...
                y2 = int(bbox[3])
                x_center, _ = get_center_of_bbox(bbox)
                cv2.putText(
                    frame,
                    "referee",
                    (int(x_center - 30), int(y2 + 40)),
                    cv2.FONT_HERSHEY_DUPLEX,  # Modern font
                    0.45,
                    (255, 255, 255),
                    1,
                )

            # Ball
            if ball_dict and "bbox" in ball_dict:
                b = ball_dict["bbox"]
                frame = self.draw_triangle(frame, ball_dict["bbox"], (0, 255, 0))

            # --- MODIFIED KMEANS FITTING (for Video Mode) ---
            # Only run this logic if we are in video mode
            if len(video_frames) > 1 and (not kmeans_fitted):
                if len(player_samples) >= 20 or (frame_num >= 30 and len(player_samples) >= 12):
                    kmeans_fitted = team_cls.warmup_fit(player_samples)
                    if kmeans_fitted:
                        print(f"Team classification fitted at frame {frame_num} with {len(player_samples)} samples")
            # --- END MODIFICATION ---

            # Possession update and overlay
            # ... (existing possession logic) ...
            if H is None and ball_world_pt is None:
                if ball_dict and "bbox" in ball_dict:
                    b = ball_dict["bbox"]
                    cx = (b[0] + b[2]) / 2.0
                    cy = (b[1] + b[3]) / 2.0
                    ball_world_pt = (cx, cy)  # Use pixel coordinates as fallback
            
            pos.update(ball_world_pt, players_world_pts, tid_to_team=team_cls.tracker_team)
            percentages = pos.get_percentages()
            
            # Ball Possession Overlay (ONLY FOR VIDEOS)
            if len(video_frames) > 1:  # Only show for video, not single image
                team_a_color = team_cls.get_team_color(0) if team_cls.team_colors_bgr is not None else (255, 0, 0)
                team_b_color = team_cls.get_team_color(1) if team_cls.team_colors_bgr is not None else (0, 0, 255)
                
                overlay = frame.copy()
                alpha = 0.8
                cv2.rectangle(overlay, (5, 5), (400, 80), (255, 255, 255), -1)
                cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
                cv2.putText(frame, "Ball Possession:", (10, 30), cv2.FONT_HERSHEY_DUPLEX, 0.65, (0, 0, 0), 2)
                cv2.putText(frame, f"Team A: {percentages.get(0,0.0):.1f}%", (10, 55), cv2.FONT_HERSHEY_DUPLEX, 0.55, team_a_color, 2)
                cv2.putText(frame, f"Team B: {percentages.get(1,0.0):.1f}%", (200, 55), cv2.FONT_HERSHEY_DUPLEX, 0.55, team_b_color, 2)
            
            # Add radar view overlay
            tracks_frame = { 'players': player_dict, 'ball': ball_dict, 'referees': referee_dict }
            frame = create_radar_view(frame, tracks_frame, team_cls, radar_size=(200, 150), 
                                    position='top-right', pitch_detector=self.pitch_detector)

            # Write directly to file if writer provided, otherwise append to list
            if output_writer is not None:
                output_writer.write(frame)
            else:
                output_video_frames.append(frame)

        if output_writer is not None:
            return None  # Frames already written to file
        return output_video_frames