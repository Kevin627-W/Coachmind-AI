from utils import read_video, save_video, get_video_properties
from trackers import Tracker 
import cv2
import os

from utils import read_video, save_video, get_video_properties
from trackers import Tracker 
import cv2
import os

def main():
    # --- 1. SET INPUT PATH (can be .jpg, .png, .mp4, .avi, etc.) ---
    # video_path = "input_video/pict2.jpg" 
    video_path = "input_video/08fd33_4 - Copy.mp4" 

    # --- 2. CHECK FILE TYPE ---
    IMAGE_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.bmp']
    _, file_ext = os.path.splitext(video_path)
    is_image = file_ext.lower() in IMAGE_EXTENSIONS

    video_frames = []
    width, height, fps, frame_count = 0, 0, 0, 0

    if is_image:
        # --- LOGIC FOR A SINGLE IMAGE ---
        print(f"Loading as single image: {video_path}")
        frame = cv2.imread(video_path)
        if frame is None:
            print(f"Error: Could not read image from {video_path}")
            return
        
        # Wrap the single frame in a list so the tracker can process it
        video_frames = [frame] 
        
        # Manually define properties
        height, width, _ = frame.shape
        fps = 24  # Use a default FPS (matches your original code)
        frame_count = 1
        
    else:
        # --- LOGIC FOR A VIDEO ---
        print(f"Loading as video: {video_path}")
        
        # Get video properties first (without loading all frames)
        width, height, fps, frame_count = get_video_properties(video_path)
        if fps <= 0:
            fps = 24  # Default FPS if not available
        
        # Read Video
        video_frames = read_video(video_path)
    
    print(f"Media properties: {width}x{height}, {fps} fps, {frame_count} frames")
    
    if len(video_frames) == 0:
        print("Error: No frames loaded from media")
        return

    # --- 3. RUN TRACKER (This part is unchanged) ---
    # Initialize Tracker
    tracker = Tracker("models/Player_Detection.pt")

    tracks = tracker.get_object_tracks(
        video_frames,
        read_from_stub=True,
        stub_path='stubs/tracks_stub.pkl'
    )
    print("Tracker finished, tracks keys:", list(tracks.keys()))

    # Interpolate Ball Positions
    tracks["ball"] = tracker.interpolate_ball_positions(tracks["ball"])

    # Create output directory if it doesn't exist
    os.makedirs("output_video", exist_ok=True)

    # --- 4. SAVE OUTPUT (Based on file type) ---
    if is_image:
        # --- Save as an Image ---
        output_path = "output_video/annotated_image.jpg"
        print(f"Saving annotated image to {output_path}...")
        
        # Get the annotated frames back from the draw function
        output_video_frames = tracker.draw_annotations(video_frames, tracks)
        
        if len(output_video_frames) > 0:
            # Save the first (and only) annotated frame
            cv2.imwrite(output_path, output_video_frames[0])
            print(f"Image saved to {output_path}")
        else:
            print("Error: Annotation failed, no output frame.")
            
    else:
        # --- Save as a Video (Your original logic) ---
        output_path = "output_video/test_output.avi"
        print(f"Saving annotated video to {output_path}...")

        # Create video writer for direct writing
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        output_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        if not output_writer.isOpened():
            print(f"Error: Could not open video writer for {output_path}")
            # Fallback to old method
            output_video_frames = tracker.draw_annotations(video_frames, tracks)
            save_video(output_video_frames, output_path)
        else:
            # Draw annotations and write directly to file
            tracker.draw_annotations(video_frames, tracks, output_writer=output_writer)
            output_writer.release()
            print(f"Video saved to {output_path}")

if __name__ == "__main__":  
    main()
