"""
LLM Analyzer untuk Football Detection System
Uses Google Gemini API (FREE - 60 req/min, high quality)
"""

import os
from PIL import Image
import io

# Import Google Generative AI
try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    print("⚠️ google-generativeai not installed. Run: pip install google-generativeai")


class FootballLLMAnalyzer:
    """
    Analyze football detection results using Google Gemini API
    """
    
    def __init__(self, api_key=None):
        """
        Initialize Gemini analyzer
        
        Args:
            api_key: Gemini API key (optional, uses GEMINI_API_KEY env var)
        """
        self.api_key = api_key
        self._gemini_model = None
    
    def _init_gemini(self):
        """Initialize Google Gemini with auto-detection of working model"""
        if not GEMINI_AVAILABLE:
            raise RuntimeError(
                "google-generativeai not installed.\n"
                "Install with: pip install google-generativeai"
            )
        
        # Get API key from parameter or environment
        api_key = self.api_key or os.getenv('GEMINI_API_KEY')
        if not api_key:
            raise RuntimeError(
                "Gemini API key not found.\n"
                "1. Get free key at: https://aistudio.google.com/app/apikey\n"
                "2. Set in .env file: GEMINI_API_KEY='your_key'"
            )
        
        genai.configure(api_key=api_key)
        
        # Try multiple models (newest to oldest) until one works
        # Use correct model names with 'models/' prefix
        models_to_try = [
            'models/gemini-2.5-flash',
            'models/gemini-2.0-flash',
            'models/gemini-flash-latest',
            'models/gemini-pro-latest'
        ]
        
        last_error = None
        for model_name in models_to_try:
            try:
                print(f"→ Trying {model_name}...")
                self._gemini_model = genai.GenerativeModel(model_name)
                
                # Test with simple text-only prompt
                test_response = self._gemini_model.generate_content("Say hi")
                
                print(f"✓ SUCCESS! Using {model_name}")
                return
                
            except Exception as e:
                last_error = str(e)
                print(f"✗ {model_name} failed: {str(e)[:80]}")
                continue
        
        # If all failed
        raise RuntimeError(
            f"All models failed. Last error: {last_error}\n\n"
            "FIX:\n"
            "1. Go to: https://console.cloud.google.com/apis/library/generativelanguage.googleapis.com\n"
            "2. Click ENABLE\n"
            "3. Wait 2-3 minutes\n"
            "4. Restart app"
        )
    
    def _compress_image(self, image_path, max_size=800):
        """
        Compress image untuk FASTER LLM processing (reduced from 1024 to 800)
        
        Args:
            image_path: Path to image file
            max_size: Max dimension in pixels (smaller = faster)
        
        Returns:
            PIL Image object (compressed)
        """
        img = Image.open(image_path)
        
        # Convert to RGB if needed
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Resize if too large (more aggressive compression)
        width, height = img.size
        if max(width, height) > max_size:
            if width > height:
                new_width = max_size
                new_height = int(height * (max_size / width))
            else:
                new_height = max_size
                new_width = int(width * (max_size / height))
            
            img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
            print(f"✓ Image compressed: {width}x{height} → {new_width}x{new_height}")
        
        return img
    
    def _build_football_prompt(self, stats):
        """Build optimized prompt for Gemini - Indonesian language, concise"""
        prompt = f"""Anda adalah analis taktik sepak bola. Analisis gambar ini dengan SINGKAT dan PADAT.

STATISTIK:
- Total Pemain: {stats.get('total_players', 0)}
- Deteksi Bola: {stats.get('ball_detection_rate', 0):.0f}%
- Tim 0: {stats.get('team_0_count', 0)} pemain ({stats.get('possession_team_0', 0):.0f}% penguasaan)
- Tim 1: {stats.get('team_1_count', 0)} pemain ({stats.get('possession_team_1', 0):.0f}% penguasaan)

Berikan analisis dalam 4-5 paragraf yang mencakup:

1. **Formasi & Posisi**: Identifikasi formasi kedua tim dan distribusi pemain
2. **Fase Permainan**: Tentukan fase saat ini (Serangan/Bertahan/Transisi)
3. **Penguasaan & Momentum**: Analisis distribusi bola dan momentum tim
4. **Insight Taktik**: 2-3 observasi taktik spesifik dan saran singkat

Gunakan bahasa profesional, singkat, padat."""
        return prompt
    
    def analyze(self, image_path, stats_dict):
        """
        Analyze football match using Gemini API
        
        Args:
            image_path: Path to annotated output image
            stats_dict: Detection statistics
        
        Returns:
            Dict with insights and metadata
        """
        import time
        start_time = time.time()
        
        try:
            # Initialize Gemini if needed
            if self._gemini_model is None:
                self._init_gemini()
            
            # Compress image
            img = self._compress_image(image_path)
            
            # Build prompt with context
            prompt = self._build_football_prompt(stats_dict)
            
            # Generate insights with Gemini
            print("→ Using Google Gemini API...")
            response = self._gemini_model.generate_content([prompt, img])
            
            processing_time = time.time() - start_time
            
            return {
                'success': True,
                'insights': response.text,
                'backend': 'gemini',
                'processing_time': processing_time,
                'error': None
            }
            
        except Exception as e:
            return {
                'success': False,
                'insights': None,
                'backend': 'gemini',
                'processing_time': time.time() - start_time,
                'error': str(e)
            }


# Singleton instance (lazy loaded)
_analyzer_instance = None

def get_analyzer(api_key=None):
    """
    Get LLM analyzer instance (singleton pattern)
    
    Args:
        api_key: Gemini API key (optional if set via env var)
    """
    global _analyzer_instance
    if _analyzer_instance is None:
        _analyzer_instance = FootballLLMAnalyzer(api_key=api_key)
    return _analyzer_instance


def analyze_image(image_path, stats_dict, api_key=None):
    """
    Convenience function for one-shot analysis using Gemini API
    
    Args:
        image_path: Path to image
        stats_dict: Detection statistics
        api_key: Gemini API key (optional)
    
    Returns:
        Dict with analysis results
    """
    analyzer = get_analyzer(api_key=api_key)
    return analyzer.analyze(image_path, stats_dict)
