#!/usr/bin/env python3
"""
Test script untuk verify Gemini API key
Run: python test_gemini_key.py
"""

import os
from dotenv import load_dotenv

# Load .env file
load_dotenv()

print("=" * 60)
print("🔍 GEMINI API KEY VALIDATION TEST")
print("=" * 60)

# Step 1: Check if .env loaded
api_key = os.getenv('GEMINI_API_KEY')

if not api_key:
    print("❌ FAILED: GEMINI_API_KEY not found in environment")
    print("\nFIX:")
    print("1. Make sure .env file exists")
    print("2. Add line: GEMINI_API_KEY=your_key_here")
    exit(1)

if api_key == "YOUR_NEW_API_KEY_HERE":
    print("❌ FAILED: You haven't replaced the placeholder!")
    print("\nFIX:")
    print("1. Open .env file")
    print("2. Replace YOUR_NEW_API_KEY_HERE with your actual API key")
    print("3. Get key from: https://aistudio.google.com/app/apikey")
    exit(1)

print(f"✅ API Key loaded from .env")
print(f"   Format: {api_key[:10]}...{api_key[-4:]} ({len(api_key)} chars)")

# Step 2: Check if google-generativeai installed
try:
    import google.generativeai as genai
    print("✅ google-generativeai library installed")
except ImportError:
    print("❌ FAILED: google-generativeai not installed")
    print("\nFIX: pip install google-generativeai")
    exit(1)

# Step 3: Test API key validity
print("\n🧪 Testing API key with real request...")
try:
    genai.configure(api_key=api_key)
    
    # Try to list available models (lightest test)
    models = genai.list_models()
    model_names = [m.name for m in models]
    
    print(f"✅ API Key VALID! Found {len(model_names)} models")
    print("\nAvailable models:")
    for name in model_names[:5]:  # Show first 5
        print(f"   - {name}")
    
    # Try a simple generation test
    print("\n🧪 Testing text generation...")
    model = genai.GenerativeModel('gemini-1.5-flash')
    response = model.generate_content("Say 'test successful' in one word")
    print(f"✅ Generation test passed!")
    print(f"   Response: {response.text.strip()}")
    
    print("\n" + "=" * 60)
    print("🎉 ALL TESTS PASSED! Your Gemini API is ready to use!")
    print("=" * 60)
    
except Exception as e:
    error_msg = str(e)
    print(f"❌ FAILED: {error_msg}")
    
    print("\n" + "=" * 60)
    print("🔧 TROUBLESHOOTING:")
    print("=" * 60)
    
    if "API_KEY_INVALID" in error_msg or "not valid" in error_msg:
        print("❌ Your API key is INVALID")
        print("\nPossible causes:")
        print("1. API key is wrong/typo")
        print("2. API key was revoked/deleted")
        print("3. API key doesn't have Gemini API access")
        print("\n✅ FIX:")
        print("1. Go to: https://aistudio.google.com/app/apikey")
        print("2. Delete old key (if exists)")
        print("3. Click 'Create API Key'")
        print("4. Copy NEW key to .env file")
        
    elif "PERMISSION_DENIED" in error_msg:
        print("❌ API not enabled for your project")
        print("\n✅ FIX:")
        print("1. Go to: https://console.cloud.google.com/apis/library/generativelanguage.googleapis.com")
        print("2. Click ENABLE")
        print("3. Wait 2-3 minutes")
        print("4. Run test again")
        
    elif "RESOURCE_EXHAUSTED" in error_msg:
        print("❌ Quota exceeded")
        print("\n✅ FIX:")
        print("Wait 1 minute (Free tier: 60 req/min)")
        
    else:
        print("❌ Unknown error")
        print("\nFull error:")
        print(error_msg)
    
    exit(1)
