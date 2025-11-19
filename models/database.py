"""
Database models dan utility functions untuk Football Analysis System
Uses SQLite untuk simplicity dan zero-cost deployment
"""

from datetime import datetime, timedelta
from flask_sqlalchemy import SQLAlchemy
import json

db = SQLAlchemy()


class Analysis(db.Model):
    """
    Stores history of all image/video analysis results
    """
    __tablename__ = 'analyses'
    
    id = db.Column(db.Integer, primary_key=True)
    
    # File information
    filename = db.Column(db.String(255), nullable=False)
    input_path = db.Column(db.String(500), nullable=False)
    output_path = db.Column(db.String(500), nullable=False)
    file_type = db.Column(db.String(10), nullable=False)  # 'image' or 'video'
    file_size_mb = db.Column(db.Float, default=0.0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    processing_time_sec = db.Column(db.Float, default=0.0)
    
    # Detection statistics (JSON-serialized for flexibility)
    statistics = db.Column(db.Text, nullable=True)  # Will store JSON
    
    # LLM insights (optional, populated only if user requests)
    llm_insights = db.Column(db.Text, nullable=True)
    llm_generated_at = db.Column(db.DateTime, nullable=True)
    
    def __repr__(self):
        return f'<Analysis {self.id}: {self.filename} ({self.file_type})>'
    
    def set_statistics(self, stats_dict):
        """Convert dict to JSON string for storage"""
        self.statistics = json.dumps(stats_dict)
    
    def get_statistics(self):
        """Parse JSON string back to dict"""
        if self.statistics:
            return json.loads(self.statistics)
        return {}
    
    def set_llm_insights(self, insights_text):
        """Store LLM-generated insights"""
        self.llm_insights = insights_text
        self.llm_generated_at = datetime.utcnow()
    
    def to_dict(self):
        """Convert to dictionary for API responses"""
        return {
            'id': self.id,
            'filename': self.filename,
            'file_type': self.file_type,
            'file_size_mb': round(self.file_size_mb, 2),
            'created_at': self.created_at.strftime('%Y-%m-%d %H:%M:%S'),
            'processing_time_sec': round(self.processing_time_sec, 2),
            'statistics': self.get_statistics(),
            'llm_insights': self.llm_insights,
            'output_url': f'/outputs/{self.filename}',
            # Add datetime object for template use
            'created_at_obj': self.created_at
        }


def init_db(app):
    """
    Initialize database with Flask app
    Call this in app.py: init_db(app)
    """
    app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///football_analysis.db'
    app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
    
    db.init_app(app)
    
    with app.app_context():
        # Create all tables
        db.create_all()
        print("✓ Database initialized: football_analysis.db")


def save_analysis(filename, input_path, output_path, file_type, 
                  file_size_mb, processing_time, stats_dict):
    """
    Save analysis result to database
    
    Args:
        filename: Output filename (e.g., 'abc123.mp4')
        input_path: Path to input file
        output_path: Path to output file
        file_type: 'image' or 'video'
        file_size_mb: File size in MB
        processing_time: Processing duration in seconds
        stats_dict: Dictionary containing detection statistics
    
    Returns:
        Analysis object (with id assigned)
    """
    analysis = Analysis(
        filename=filename,
        input_path=input_path,
        output_path=output_path,
        file_type=file_type,
        file_size_mb=file_size_mb,
        processing_time_sec=processing_time
    )
    analysis.set_statistics(stats_dict)
    
    db.session.add(analysis)
    db.session.commit()
    
    return analysis


def get_all_analyses(limit=100, offset=0, file_type=None):
    """
    Retrieve analysis history with pagination
    
    Args:
        limit: Max number of results
        offset: Skip first N results
        file_type: Filter by 'image' or 'video' (None = all)
    
    Returns:
        List of Analysis objects
    """
    query = Analysis.query.order_by(Analysis.created_at.desc())
    
    if file_type:
        query = query.filter_by(file_type=file_type)
    
    return query.limit(limit).offset(offset).all()


def get_analysis_by_id(analysis_id):
    """Get single analysis by ID"""
    return Analysis.query.get(analysis_id)


def delete_old_analyses(days=30):
    """
    Delete analyses older than N days (cleanup utility)
    
    Args:
        days: Number of days to retain
    
    Returns:
        Number of deleted records
    """
    cutoff_date = datetime.utcnow() - timedelta(days=days)
    old_analyses = Analysis.query.filter(Analysis.created_at < cutoff_date).all()
    
    count = len(old_analyses)
    for analysis in old_analyses:
        db.session.delete(analysis)
    
    db.session.commit()
    return count


def delete_analysis_by_id(analysis_id):
    """
    Delete single analysis by ID
    
    Args:
        analysis_id: ID of analysis to delete
    
    Returns:
        Boolean success status
    """
    try:
        analysis = Analysis.query.get(analysis_id)
        if analysis:
            # Delete associated files
            import os
            if os.path.exists(analysis.input_path):
                os.remove(analysis.input_path)
            if os.path.exists(analysis.output_path):
                os.remove(analysis.output_path)
            
            # Delete from database
            db.session.delete(analysis)
            db.session.commit()
            return True
        return False
    except Exception as e:
        db.session.rollback()
        print(f"Error deleting analysis: {e}")
        return False


def delete_all_analyses():
    """
    Delete ALL analyses (use with caution!)
    
    Returns:
        Number of deleted records
    """
    try:
        analyses = Analysis.query.all()
        count = len(analyses)
        
        for analysis in analyses:
            # Delete files
            try:
                import os
                if os.path.exists(analysis.input_path):
                    os.remove(analysis.input_path)
                if os.path.exists(analysis.output_path):
                    os.remove(analysis.output_path)
            except:
                pass  # File might not exist
            
            db.session.delete(analysis)
        
        db.session.commit()
        return count
    except Exception as e:
        db.session.rollback()
        print(f"Error deleting all analyses: {e}")
        return 0


def clear_database_completely():
    """
    Nuclear option: Drop and recreate all tables
    WARNING: This will delete EVERYTHING!
    """
    db.drop_all()
    db.create_all()
    print("✓ Database cleared and recreated")


def calculate_spider_metrics(stats_dict):
    """
    Calculate normalized metrics (0-100 scale) for spider graph
    
    Metrics:
    1. Detection Count - Number of unique objects detected
    2. Confidence Score - Average detection confidence
    3. Tracking Consistency - How stable tracking IDs are (ByteTrack is always high)
    4. Ball Detection Rate - Percentage of frames with ball detected
    5. Team Classification - How well teams are separated
    6. Processing Speed - FPS normalized to 100
    
    Args:
        stats_dict: Statistics dictionary from analysis
    
    Returns:
        Dict with 6 metrics scaled 0-100
    """
    # Default values
    metrics = {
        'detection_count': 0,
        'confidence_score': 0,
        'tracking_consistency': 0,
        'ball_detection_rate': 0,
        'team_classification': 0,
        'processing_speed': 0
    }
    
    # 1. Detection Count (normalize: 0 players = 0, 22+ players = 100)
    unique_players = stats_dict.get('unique_players', 0)
    unique_referees = stats_dict.get('unique_referees', 0)
    total_detections = unique_players + unique_referees
    metrics['detection_count'] = min(100, (total_detections / 22.0) * 100)
    
    # 2. Confidence Score (already 0-100 percentage)
    avg_conf = stats_dict.get('avg_confidence', 0)
    metrics['confidence_score'] = avg_conf if avg_conf > 0 else 0
    
    # 3. Tracking Consistency (ByteTrack is consistently excellent)
    metrics['tracking_consistency'] = 85
    
    # 4. Ball Detection Rate
    metrics['ball_detection_rate'] = stats_dict.get('ball_detection_rate', 0)
    
    # 5. Team Classification Success (percentage of players classified)
    team_classified = stats_dict.get('team_classified', 0)
    total_players = max(1, unique_players)
    metrics['team_classification'] = min(100, (team_classified / total_players) * 100)
    
    # 6. Processing Speed (normalize: 1 fps = 4, 24 fps = 100)
    processing_time = stats_dict.get('processing_time', 1)
    fps = stats_dict.get('fps', 24)
    processing_fps = fps / max(1, processing_time)
    metrics['processing_speed'] = min(100, (processing_fps / 24.0) * 100)
    
    return metrics
