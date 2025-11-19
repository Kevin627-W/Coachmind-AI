import numpy as np
import cv2

try:
    from sklearn.cluster import KMeans
except Exception:
    KMeans = None


def _extract_torso_hsv(frame, bbox):
    x1, y1, x2, y2 = map(int, bbox)
    w = max(1, x2 - x1)
    h = max(1, y2 - y1)

    tx1 = x1 + int(0.2 * w)
    tx2 = x2 - int(0.2 * w)
    ty1 = y1 + int(0.25 * h)
    ty2 = y1 + int(0.55 * h)

    tx1 = max(0, tx1)
    ty1 = max(0, ty1)
    tx2 = min(frame.shape[1] - 1, tx2)
    ty2 = min(frame.shape[0] - 1, ty2)
    if tx2 <= tx1 or ty2 <= ty1:
        return None
    patch = frame[ty1:ty2, tx1:tx2]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    med = np.median(hsv.reshape(-1, 3), axis=0)
    return med.astype(np.float32)


class TeamClassifier:
    def __init__(self):
        self.kmeans = None
        self.centroids = None
        self.tracker_samples = {}
        self.tracker_team = {}
        self.team_colors_bgr = None  # Will store BGR colors for each team

    def warmup_fit(self, samples):
        if KMeans is None:
            print("Warning: scikit-learn not available. Team classification disabled.")
            return False
        if len(samples) < 8:
            return False
        # Convert to numpy array
        samples_array = np.array(samples, dtype=np.float32)
        # Remove any NaN or inf values
        valid_mask = np.isfinite(samples_array).all(axis=1)
        samples_array = samples_array[valid_mask]
        if len(samples_array) < 8:
            return False
        # Fit KMeans with multiple initializations for better results
        self.kmeans = KMeans(n_clusters=2, n_init=10, random_state=0, max_iter=300)
        self.kmeans.fit(samples_array)
        self.centroids = self.kmeans.cluster_centers_.astype(np.float32)
        
        # Convert HSV centroids to BGR colors for tracker visualization
        self.team_colors_bgr = {}
        for team_idx in range(2):
            # HSV values from cv2.cvtColor are already in OpenCV format:
            # H: [0-179], S: [0-255], V: [0-255]
            hsv_centroid = self.centroids[team_idx].copy()
            # Ensure values are in valid range
            hsv_centroid[0] = min(179, max(0, hsv_centroid[0]))  # H: 0-179
            hsv_centroid[1] = min(255, max(0, hsv_centroid[1]))  # S: 0-255
            hsv_centroid[2] = min(255, max(0, hsv_centroid[2]))  # V: 0-255
            
            hsv_array = hsv_centroid.astype(np.uint8).reshape(1, 1, 3)
            bgr_color = cv2.cvtColor(hsv_array, cv2.COLOR_HSV2BGR)[0, 0]
            # Ensure color is bright enough for visibility
            bgr_color = self._enhance_color_visibility(bgr_color)
            self.team_colors_bgr[team_idx] = tuple(map(int, bgr_color))
        
        print(f"Team classification fitted: {len(samples_array)} samples")
        print(f"Team 0 color (BGR): {self.team_colors_bgr[0]}")
        print(f"Team 1 color (BGR): {self.team_colors_bgr[1]}")
        return True
    
    def _enhance_color_visibility(self, bgr_color):
        """Enhance color brightness and saturation for better visibility on video."""
        # Convert to HSV for easier manipulation
        bgr_array = np.array([[bgr_color]], dtype=np.uint8)
        hsv = cv2.cvtColor(bgr_array, cv2.COLOR_BGR2HSV)[0, 0].copy()
        
        # Increase saturation (make color more vibrant)
        # If saturation is low, boost it significantly
        if hsv[1] < 100:
            hsv[1] = min(255, int(hsv[1] * 2.0))  # Double saturation for low-sat colors
        else:
            hsv[1] = min(255, int(hsv[1] * 1.3))  # Moderate boost for already saturated
        
        # Ensure good brightness for visibility
        # Target brightness around 180-200 for good visibility
        if hsv[2] < 80:
            hsv[2] = 180  # Very dark colors -> bright
        elif hsv[2] < 120:
            hsv[2] = min(200, int(hsv[2] * 1.5))  # Dark colors -> brighter
        elif hsv[2] > 220:
            hsv[2] = 200  # Very bright -> slightly dimmer for contrast
        
        # Convert back to BGR
        hsv_array = np.array([[[hsv[0], hsv[1], hsv[2]]]], dtype=np.uint8)
        bgr_enhanced = cv2.cvtColor(hsv_array, cv2.COLOR_HSV2BGR)[0, 0]
        return bgr_enhanced
    
    def get_team_color(self, team_idx):
        """Get BGR color for a team based on detected jersey color."""
        if self.team_colors_bgr is None or team_idx not in self.team_colors_bgr:
            # Fallback to default colors
            return COLOR_BLUE if team_idx == 0 else COLOR_RED
        return self.team_colors_bgr[team_idx]

    def predict_team_idx(self, hsv_vec):
        if self.centroids is None or hsv_vec is None:
            return None
        d = np.linalg.norm(self.centroids - hsv_vec[None, :], axis=1)
        return int(np.argmin(d))

    def update_tracker(self, tid, hsv_vec):
        if hsv_vec is None:
            return
        self.tracker_samples.setdefault(tid, []).append(hsv_vec)
        if self.centroids is None:
            return
        # Use more samples for more stable prediction
        recent = self.tracker_samples[tid][-10:]  # Use last 10 samples
        preds = [self.predict_team_idx(v) for v in recent if v is not None]
        if preds:
            # Majority vote
            team_idx = int(np.bincount(np.array(preds)).argmax())
            self.tracker_team[tid] = team_idx

    def get_team(self, tid):
        return self.tracker_team.get(tid, None)


def apply_homography(pt, H):
    x, y = pt
    vec = np.array([x, y, 1.0], dtype=np.float32)
    w = H @ vec
    if w[2] == 0:
        return None
    return (float(w[0] / w[2]), float(w[1] / w[2]))


class Kinematics:
    def __init__(self, fps, ema_alpha=0.2):
        self.dt = 1.0 / float(max(1.0, fps))
        self.prev_world = {}
        self.distance_m = {}
        self.speed_mps = {}
        self.alpha = float(ema_alpha)

    def update(self, tid, foot_pt_img, H=None, px_to_m=None):
        if foot_pt_img is None:
            return None
        if H is not None:
            world = apply_homography(foot_pt_img, H)
        else:
            if px_to_m is None:
                px_to_m = 0.02  # fallback ~2 cm/pixel (rough)
            world = tuple(np.array(foot_pt_img) * float(px_to_m))
        if world is None:
            return None
        prev = self.prev_world.get(tid)
        self.prev_world[tid] = world
        if prev is None:
            return world
        ds = float(np.linalg.norm(np.array(world) - np.array(prev)))
        self.distance_m[tid] = self.distance_m.get(tid, 0.0) + ds
        inst_speed = ds / self.dt
        smoothed = self.speed_mps.get(tid, inst_speed)
        smoothed = self.alpha * inst_speed + (1.0 - self.alpha) * smoothed
        self.speed_mps[tid] = smoothed
        return world

    def get_speed_kmh(self, tid):
        return float(self.speed_mps.get(tid, 0.0) * 3.6)

    def get_distance_m(self, tid):
        return float(self.distance_m.get(tid, 0.0))


class PossessionTracker:
    def __init__(self, fps, dist_thresh_m=1.8, hold_frames=6):
        self.dt = 1.0 / float(max(1.0, fps))
        self.dist_thresh_m = float(dist_thresh_m)
        self.hold_frames = int(hold_frames)
        self.current_owner_tid = None
        self.candidate_tid = None
        self.candidate_count = 0
        self.team_time_s = {0: 0.0, 1: 0.0}

    def update(self, ball_world_pt, players_world_pts, tid_to_team):
        if ball_world_pt is None or not players_world_pts:
            self._accumulate_time(None, tid_to_team)
            return
        best_tid = None
        best_d = 1e9
        bw = np.array(ball_world_pt)
        for tid, p in players_world_pts:
            d = float(np.linalg.norm(bw - np.array(p)))
            if d < best_d:
                best_d = d
                best_tid = tid
        
        # Auto-detect if using pixel coordinates (distances > 10) or meters (distances < 10)
        # Adjust threshold accordingly
        if best_d > 10:  # Likely pixel coordinates
            # Use pixel-based threshold (approximately 50-80 pixels for ball possession)
            threshold = 60.0  # pixels
        else:  # Likely meter coordinates
            threshold = self.dist_thresh_m
        
        new_owner_tid = best_tid if best_d <= threshold else None
        if new_owner_tid != self.current_owner_tid:
            if new_owner_tid is None:
                self.candidate_tid = None
                self.candidate_count = 0
            else:
                if self.candidate_tid == new_owner_tid:
                    self.candidate_count += 1
                    if self.candidate_count >= self.hold_frames:
                        self.current_owner_tid = new_owner_tid
                        self.candidate_tid = None
                        self.candidate_count = 0
                else:
                    self.candidate_tid = new_owner_tid
                    self.candidate_count = 1
        else:
            self.candidate_tid = None
            self.candidate_count = 0
        self._accumulate_time(self.current_owner_tid, tid_to_team)

    def _accumulate_time(self, owner_tid, tid_to_team):
        team = None
        if owner_tid is not None:
            team = tid_to_team.get(owner_tid, None)
        if team in (0, 1):
            self.team_time_s[team] += self.dt

    def get_percentages(self):
        total = sum(self.team_time_s.values())
        if total <= 1e-6:
            return {0: 0.0, 1: 0.0}
        return {k: 100.0 * v / total for k, v in self.team_time_s.items()}


# Colors (BGR)
COLOR_BLUE = (255, 0, 0)
COLOR_RED = (0, 0, 255)
COLOR_YELLOW = (0, 255, 255)
COLOR_WHITE = (255, 255, 255)
COLOR_GRAY = (128, 128, 128)


def color_for_role(role, team_idx, team_classifier=None):
    """
    Get color for a role. If team_classifier is provided and has detected team colors,
    use those colors. Otherwise use default colors.
    """
    if role == 'referee':
        return COLOR_YELLOW
    if role in ('player', 'goalkeeper'):
        if team_idx is None:
            return COLOR_GRAY
        # Use detected team colors if available
        if team_classifier is not None and team_classifier.team_colors_bgr is not None:
            return team_classifier.get_team_color(team_idx)
        # Fallback to default colors
        if team_idx == 0:
            return COLOR_BLUE
        if team_idx == 1:
            return COLOR_RED
        return COLOR_GRAY
    if role == 'ball':
        return COLOR_WHITE
    return COLOR_GRAY


def extract_player_feature_hsv(frame, bbox):
    return _extract_torso_hsv(frame, bbox)


