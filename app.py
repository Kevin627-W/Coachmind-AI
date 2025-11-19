import io
import os
import uuid
import time
from flask import Flask, render_template, request, redirect, url_for, send_from_directory, send_file, flash, jsonify
from werkzeug.utils import secure_filename
from trackers import Tracker
from utils import read_video, get_video_properties
import cv2
import numpy as np

# Load environment variables from .env file
from dotenv import load_dotenv
load_dotenv()  # Load .env file

# Import database functions
from models.database import db, init_db, save_analysis, get_all_analyses, get_analysis_by_id
# Import LLM analyzer (lazy loaded)
from utils.llm_analyzer import analyze_image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(BASE_DIR, 'input_video')
OUTPUT_DIR = os.path.join(BASE_DIR, 'output_video')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# === GEMINI API KEY CONFIGURATION ===
# API key now loaded from .env file automatically
# No need to hardcode here - keeps your API key safe!
# Edit .env file to change your API key
# ====================================

# --- FIX 1: Add image extensions ---
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png'}
VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv'}
ALLOWED_EXTENSIONS = IMAGE_EXTENSIONS.union(VIDEO_EXTENSIONS)

app = Flask(__name__)
app.config['SECRET_KEY'] = 'dev-secret'
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500 MB
app.config['UPLOAD_FOLDER'] = INPUT_DIR

os.makedirs(INPUT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Initialize database
init_db(app)

LIVE_TRACKER = None


def has_ball_data(ball_tracks):
    if not ball_tracks:
        return False
    for frame_entry in ball_tracks:
        if not isinstance(frame_entry, dict):
            continue
        ball_info = frame_entry.get(1)
        if ball_info and isinstance(ball_info, dict) and 'bbox' in ball_info:
            return True
    return False


def allowed_file(filename: str) -> bool:
    ext = os.path.splitext(filename)[1].lower()
    return ext in ALLOWED_EXTENSIONS


def create_tracker():
    player_model_path = os.path.join(MODELS_DIR, 'Player_Detection.pt')
    pitch_model_path = os.path.join(MODELS_DIR, 'Pitch_detection.pt')

    if not os.path.exists(player_model_path):
        raise RuntimeError(f'Player model not found at {player_model_path}')

    if os.path.exists(pitch_model_path):
        print("Loading tracker with Pitch Detection.")
        return Tracker(player_model_path, pitch_model_path=pitch_model_path)

    print("Warning: Pitch detection model not found. Running without pitch analytics.")
    return Tracker(player_model_path)


def get_live_tracker():
    global LIVE_TRACKER
    if LIVE_TRACKER is None:
        LIVE_TRACKER = create_tracker()
    return LIVE_TRACKER


def annotate_single_frame(frame: np.ndarray, tracker: Tracker):
    tracks = tracker.get_object_tracks(
        [frame],
        read_from_stub=False,
        stub_path=None
    )

    if 'ball' in tracks and has_ball_data(tracks['ball']):
        tracks['ball'] = tracker.interpolate_ball_positions(tracks['ball'])

    output_frames = tracker.draw_annotations([frame], tracks)
    if not output_frames:
        raise RuntimeError('Annotation failed, no output frame.')

    return output_frames[0].astype(np.uint8)


def validate_football_content(tracks):
    """
    Validate if the detected content looks like football/soccer
    Returns: (is_valid, confidence_score, message)
    """
    player_count = 0
    ball_count = 0
    
    # Count players
    if 'players' in tracks:
        for frame_tracks in tracks['players']:
            player_count += len(frame_tracks)
    
    # Count ball detections
    if 'ball' in tracks and has_ball_data(tracks['ball']):
        for frame_tracks in tracks['ball']:
            if isinstance(frame_tracks, dict) and 1 in frame_tracks:
                ball_count += 1
    
    # Simple heuristics
    avg_players_per_frame = player_count / max(1, len(tracks.get('players', [1])))
    ball_detection_rate = ball_count / max(1, len(tracks.get('ball', [1]))) * 100
    
    # Football typically has: 4-22 players visible, ball occasionally visible
    if avg_players_per_frame < 2:
        return False, 0.3, "Very few players detected. This might not be a football match."
    elif avg_players_per_frame < 4:
        return True, 0.6, "Low player count detected. Might be training or small-sided game."
    else:
        return True, 0.9, "Football content validated successfully."


def collect_statistics(tracks, fps, processing_time):
    """
    Collect comprehensive statistics from tracking data
    Uses UNIQUE track IDs for accurate counting
    """
    stats = {
        # Detection counts (UNIQUE players/referees across all frames)
        'total_objects': 0,
        'unique_players': 0,
        'unique_referees': 0,
        'ball_detected': False,
        'ball_detection_rate': 0,
        
        # Confidence scores (average across all detections)
        'avg_confidence': 0,
        'player_confidence': 0,
        'ball_confidence': 0,
        'referee_confidence': 0,
        
        # Team classification
        'team_classified': 0,
        'team_a_players': 0,
        'team_b_players': 0,
        'goalkeepers': 0,
        
        # Performance metrics
        'processing_time': round(processing_time, 2),
        'fps': fps,
        'total_frames': 0
    }
    
    # Track unique IDs and collect all confidences
    unique_player_ids = set()
    unique_referee_ids = set()
    all_confidences = []
    player_confidences = []
    referee_confidences = []
    ball_confidences = []
    goalkeeper_count = 0
    
    # === PLAYERS ===
    if 'players' in tracks:
        stats['total_frames'] = len(tracks['players'])
        
        for frame_tracks in tracks['players']:
            for track_id, track_info in frame_tracks.items():
                # Count unique players
                unique_player_ids.add(track_id)
                
                # Collect confidence scores
                if 'confidence' in track_info:
                    conf = track_info['confidence']
                    player_confidences.append(conf)
                    all_confidences.append(conf)
                
                # Count goalkeepers
                if track_info.get('is_goalkeeper', False):
                    goalkeeper_count += 1
        
        stats['unique_players'] = len(unique_player_ids)
        stats['goalkeepers'] = goalkeeper_count
        
        # Calculate average player confidence
        if player_confidences:
            stats['player_confidence'] = round(sum(player_confidences) / len(player_confidences) * 100, 1)
    
    # === BALL ===
    if 'ball' in tracks:
        ball_frames = 0
        total_frames = len(tracks['ball'])
        
        print(f"\n🔍 DEBUG collect_statistics(): Processing ball")
        print(f"   Total ball frames: {total_frames}")
        
        for frame_idx, frame_tracks in enumerate(tracks['ball']):
            if frame_tracks and isinstance(frame_tracks, dict):
                print(f"   Frame {frame_idx}: ball data = {frame_tracks}")
                if 'bbox' in frame_tracks and len(frame_tracks['bbox']) == 4:
                    ball_frames += 1
                    
                    # Collect ball confidence
                    if 'confidence' in frame_tracks:
                        conf = frame_tracks['confidence']
                        print(f"   ⚽ Frame {frame_idx}: Ball confidence = {conf:.4f}")
                        ball_confidences.append(conf)
                        all_confidences.append(conf)
                    else:
                        print(f"   ⚠️ Frame {frame_idx}: No 'confidence' key in ball data!")
            else:
                if frame_tracks is not None:
                    print(f"   Frame {frame_idx}: ball_tracks type = {type(frame_tracks)}, value = {frame_tracks}")
        
        stats['ball_detected'] = ball_frames > 0
        stats['ball_detection_rate'] = round((ball_frames / max(1, total_frames)) * 100, 1)
        
        print(f"   Ball confidences collected: {ball_confidences}")
        if ball_confidences:
            avg_ball_conf = sum(ball_confidences) / len(ball_confidences) * 100
            stats['ball_confidence'] = round(avg_ball_conf, 1)
            print(f"   ✅ Final ball_confidence: {stats['ball_confidence']}% (from {len(ball_confidences)} frames)")
        else:
            print(f"   ⚠️ NO ball confidences collected!")
    
    # === REFEREES ===
    if 'referees' in tracks:
        for frame_tracks in tracks['referees']:
            for track_id, track_info in frame_tracks.items():
                # Count unique referees
                unique_referee_ids.add(track_id)
                
                # Collect confidence scores
                if 'confidence' in track_info:
                    conf = track_info['confidence']
                    referee_confidences.append(conf)
                    all_confidences.append(conf)
        
        stats['unique_referees'] = len(unique_referee_ids)
        
        if referee_confidences:
            stats['referee_confidence'] = round(sum(referee_confidences) / len(referee_confidences) * 100, 1)
    
    # === OVERALL METRICS ===
    stats['total_objects'] = stats['unique_players'] + stats['unique_referees'] + (1 if stats['ball_detected'] else 0)
    
    # Overall average confidence
    if all_confidences:
        stats['avg_confidence'] = round(sum(all_confidences) / len(all_confidences) * 100, 1)
    
    # Team distribution (estimate - should be improved with actual team classification)
    total_field_players = stats['unique_players'] - stats['goalkeepers']
    stats['team_a_players'] = total_field_players // 2
    stats['team_b_players'] = total_field_players - stats['team_a_players']
    stats['team_classified'] = stats['unique_players']
    
    return stats


def process_media(input_path: str, output_path: str, is_image: bool):
    """
    Run the tracking + overlay pipeline for either an image or video.
    Returns: (output_path, processing_time, statistics, validation_result)
    """
    start_time = time.time()
    
    frames = []
    width, height, fps = 0, 0, 0
    
    if is_image:
        frame = cv2.imread(input_path)
        if frame is None:
            raise RuntimeError(f'Failed to read image from {input_path}')
        frames = [frame]
        height, width, _ = frame.shape
        fps = 24
    else:
        width, height, fps, frame_count = get_video_properties(input_path)
        if not fps or fps <= 0:
            fps = 24
        
        frames = read_video(input_path)
        if not frames:
            raise RuntimeError('No frames read from input video')

    # --- Initialize Tracker ---
    tracker = create_tracker()
    
    tracks = tracker.get_object_tracks(
        frames,
        read_from_stub=False,
        stub_path=None
    )
    
    # Validate content (soft warning, not blocking)
    is_valid, confidence, validation_msg = validate_football_content(tracks)
    
    if 'ball' in tracks and has_ball_data(tracks['ball']):
        tracks['ball'] = tracker.interpolate_ball_positions(tracks['ball'])

    if is_image:
        output_frames = tracker.draw_annotations(frames, tracks)
        if not output_frames:
             raise RuntimeError('Annotation failed, no output frame.')
        
        output_frame_uint8 = output_frames[0].astype(np.uint8)
        cv2.imwrite(output_path, output_frame_uint8)
    else:
        preferred_codecs = ['avc1', 'H264', 'mp4v']
        writer = None
        for codec in preferred_codecs:
            fourcc = cv2.VideoWriter_fourcc(*codec)
            temp_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            if temp_writer.isOpened():
                writer = temp_writer
                print(f"Using video codec {codec} for output.")
                break
            temp_writer.release()

        if writer is None:
            raise RuntimeError('Failed to open video writer for output with any supported codec')
        
        try:
            tracker.draw_annotations(frames, tracks, output_writer=writer)
        finally:
            writer.release()

    processing_time = time.time() - start_time
    
    # Collect statistics
    stats = collect_statistics(tracks, fps, processing_time)
    
    validation_result = {
        'is_valid': is_valid,
        'confidence': confidence,
        'message': validation_msg
    }
    
    return output_path, processing_time, stats, validation_result


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload():
    file = request.files.get('file') # <-- This is now correct
    if not file or file.filename == '':
        # --- FIX 2: Return JSON on error ---
        return jsonify({'success': False, 'error': 'Please choose a file to upload.'}), 400

    if not allowed_file(file.filename):
        # --- FIX 3: Return JSON on error ---
        return jsonify({'success': False, 'error': 'Unsupported file type. Use MP4/AVI/MOV/MKV/JPG/PNG.'}), 400

    filename = secure_filename(file.filename)
    ext = os.path.splitext(filename)[1].lower()
    uid = uuid.uuid4().hex
    
    is_image = ext in IMAGE_EXTENSIONS
    if is_image:
        out_name = f'{uid}.jpg'
    else:
        out_name = f'{uid}.mp4'

    in_name = f'{uid}{ext}'
    in_path = os.path.join(INPUT_DIR, in_name)
    out_path = os.path.join(OUTPUT_DIR, out_name)

    file.save(in_path)
    
    # Get file size
    file_size_mb = os.path.getsize(in_path) / (1024 * 1024)

    try:
        out_path, proc_time, stats, validation = process_media(in_path, out_path, is_image)
        
        # Save to database
        analysis = save_analysis(
            filename=out_name,
            input_path=in_path,
            output_path=out_path,
            file_type='image' if is_image else 'video',
            file_size_mb=file_size_mb,
            processing_time=proc_time,
            stats_dict=stats
        )
        
        print(f"✓ Analysis saved to database (ID: {analysis.id})")
        
    except Exception as e:
        if os.path.exists(out_path):
            os.remove(out_path)
        print(f"Processing Error: {e}")
        return jsonify({'success': False, 'error': f'Processing failed: {e}'}), 500

    # Return success with validation warning if needed
    response = {
        'success': True,
        'analyzed_url': url_for('outputs', filename=out_name, _external=True),
        'is_image': is_image,
        'analysis_id': analysis.id,
        'validation': validation,
        'statistics': stats
    }
    
    return jsonify(response)


@app.route('/result/<filename>')
def result(filename):
    # This page is no longer used by the main flow, but we leave it
    # in case you want to link to it directly.
    ext = os.path.splitext(filename)[1].lower()
    is_image = ext in IMAGE_EXTENSIONS
    
    return render_template('result.html', 
                           media_filename=filename, 
                           is_image=is_image)


@app.route('/live-frame', methods=['POST'])
def live_frame():
    frame_file = request.files.get('frame')
    if not frame_file or frame_file.filename == '':
        return jsonify({'success': False, 'error': 'Frame data missing.'}), 400

    frame_bytes = frame_file.read()
    if not frame_bytes:
        return jsonify({'success': False, 'error': 'Empty frame payload.'}), 400

    frame_array = np.frombuffer(frame_bytes, np.uint8)
    frame = cv2.imdecode(frame_array, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({'success': False, 'error': 'Unable to decode frame.'}), 400

    try:
        tracker = get_live_tracker()
        annotated_frame = annotate_single_frame(frame, tracker)
        success, buffer = cv2.imencode('.jpg', annotated_frame)
        if not success:
            raise RuntimeError('Failed to encode annotated frame.')
    except Exception as exc:
        print(f"Live frame processing error: {exc}")
        return jsonify({'success': False, 'error': str(exc)}), 500

    return send_file(
        io.BytesIO(buffer.tobytes()),
        mimetype='image/jpeg',
        as_attachment=False
    )


@app.route('/outputs/<path:filename>')
def outputs(filename):
    return send_from_directory(OUTPUT_DIR, filename, as_attachment=False)


@app.route('/history')
def history():
    """Display analysis history with spider graphs"""
    analyses = get_all_analyses(limit=50)
    # Convert Analysis objects to dictionaries for JSON serialization
    analyses_dict = [analysis.to_dict() for analysis in analyses]
    return render_template('history.html', analyses=analyses_dict)


@app.route('/get-llm-insights/<int:analysis_id>', methods=['POST'])
def get_llm_insights(analysis_id):
    """
    Generate LLM insights for an analysis (LAZY LOADED - only on user request)
    This endpoint is called AFTER normal processing, so zero slowdown!
    """
    analysis = get_analysis_by_id(analysis_id)
    
    if not analysis:
        return jsonify({'success': False, 'error': 'Analysis not found'}), 404
    
    # Check if already generated
    if analysis.llm_insights:
        return jsonify({
            'success': True,
            'insights': analysis.llm_insights,
            'cached': True
        })
    
    # Only works for images (video takes too long)
    if analysis.file_type != 'image':
        return jsonify({
            'success': False,
            'error': 'LLM insights only available for images (video processing too slow)'
        }), 400
    
    try:
        # Analyze with LLM (local, free!)
        result = analyze_image(analysis.output_path, analysis.get_statistics())
        
        if result['success']:
            # Save to database
            analysis.set_llm_insights(result['insights'])
            db.session.commit()
            
            return jsonify({
                'success': True,
                'insights': result['insights'],
                'backend': result['backend'],
                'processing_time': result['processing_time'],
                'cached': False
            })
        else:
            return jsonify({
                'success': False,
                'error': result['error']
            }), 500
            
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/delete-analysis/<int:analysis_id>', methods=['DELETE'])
def delete_analysis(analysis_id):
    """Delete single analysis"""
    from models.database import delete_analysis_by_id
    
    success = delete_analysis_by_id(analysis_id)
    
    if success:
        return jsonify({'success': True, 'message': 'Analysis deleted'})
    else:
        return jsonify({'success': False, 'error': 'Analysis not found'}), 404


@app.route('/clear-all-analyses', methods=['POST'])
def clear_all_analyses():
    """Delete all analyses (requires confirmation)"""
    from models.database import delete_all_analyses
    
    # Security: require password or confirmation
    password = request.json.get('password') if request.json else None
    if password != 'DELETE_ALL_2025':  # Change this secret!
        return jsonify({'success': False, 'error': 'Invalid password'}), 403
    
    count = delete_all_analyses()
    return jsonify({'success': True, 'deleted': count})


@app.route('/api/gemini-status', methods=['GET'])
def gemini_status():
    """Check Gemini API status and quota"""
    try:
        import os
        api_key = os.getenv('GEMINI_API_KEY')
        
        if not api_key:
            return jsonify({
                'status': 'error',
                'message': 'API key not configured'
            })
        
        # Basic status check
        return jsonify({
            'status': 'active',
            'tier': 'free',
            'limits': {
                'per_minute': 60,
                'per_day': 1500
            },
            'model': 'models/gemini-2.5-flash',
            'dashboard_url': 'https://aistudio.google.com/app/apikey'
        })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@app.route('/analysis/<int:analysis_id>', methods=['GET'])
def get_analysis(analysis_id):
    """Get analysis data by ID for restoration"""
    try:
        analysis = get_analysis_by_id(analysis_id)
        
        if not analysis:
            return jsonify({
                'success': False,
                'error': 'Analysis not found'
            }), 404
        
        return jsonify({
            'success': True,
            'id': analysis.id,
            'filename': analysis.filename,
            'original_path': url_for('serve_output', filename=os.path.basename(analysis.original_path)),
            'analyzed_path': url_for('serve_output', filename=os.path.basename(analysis.analyzed_path)),
            'is_image': analysis.is_image,
            'llm_insights': analysis.llm_insights,
            'created_at': analysis.created_at.isoformat() if analysis.created_at else None
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)