#!/usr/bin/env python3
"""Quick test untuk check API key dari .env dan system"""

import os
from dotenv import load_dotenv

print("=" * 70)
print("🔍 API KEY SOURCE CHECK")
print("=" * 70)

# Check system env var (before loading .env)
system_key = os.getenv('GEMINI_API_KEY')
print(f"\n1️⃣ System Environment Variable:")
if system_key:
    print(f"   ✅ Found: {system_key[:15]}...{system_key[-4:]} ({len(system_key)} chars)")
else:
    print(f"   ❌ Not set")

# Load .env
print(f"\n2️⃣ Loading .env file...")
load_dotenv(override=True)

# Check after loading .env
dotenv_key = os.getenv('GEMINI_API_KEY')
print(f"   After load_dotenv():")
if dotenv_key:
    print(f"   ✅ Found: {dotenv_key[:15]}...{dotenv_key[-4:]} ({len(dotenv_key)} chars)")
else:
    print(f"   ❌ Not found")

# Check if they're different
if system_key and dotenv_key and system_key != dotenv_key:
    print(f"\n⚠️  WARNING: System env var DIFFERENT from .env file!")
    print(f"   .env will override system env var when using load_dotenv()")

# Test the key
print(f"\n3️⃣ Testing API key with Google Gemini...")
try:
    import google.generativeai as genai
    
    if not dotenv_key:
        print("   ❌ No API key to test")
    else:
        genai.configure(api_key=dotenv_key)
        
        # Try different models (auto-fallback) with correct names
        models_to_try = [
            'models/gemini-2.5-flash',
            'models/gemini-2.0-flash',
            'models/gemini-flash-latest'
        ]
        working_model = None
        
        for model_name in models_to_try:
            try:
                print(f"   → Trying {model_name}...")
                model = genai.GenerativeModel(model_name)
                response = model.generate_content("Say 'OK' in one word")
                working_model = model_name
                print(f"   ✅ SUCCESS using {model_name}!")
                print(f"   Response: {response.text.strip()}")
                break
            except Exception as e:
                if "404" in str(e) or "not found" in str(e):
                    print(f"   ⚠️  {model_name} not available")
                    continue
                else:
                    raise e
        
        if working_model:
            print("\n" + "=" * 70)
            print("🎉 SUCCESS! Your Gemini API key is working!")
            print(f"   Working model: {working_model}")
            print("=" * 70)
        else:
            raise RuntimeError("No models available")
        
except Exception as e:
    error = str(e)
    print(f"   ❌ FAILED: {error[:100]}...")
    
    if "API_KEY_INVALID" in error or "not valid" in error:
        print("\n" + "=" * 70)
        print("❌ API KEY IS INVALID")
        print("=" * 70)
        print("\n🔧 POSSIBLE CAUSES:")
        print("   1. Wrong API key (typo when copying)")
        print("   2. API key was deleted/revoked")
        print("   3. API key doesn't have Gemini API enabled")
        print("   4. Used old PaLM API key instead of Gemini key")
        print("\n✅ FIX:")
        print("   1. Go to: https://aistudio.google.com/app/apikey")
        print("   2. Make sure you're logged in")
        print("   3. Click 'Create API Key' (or use existing valid key)")
        print("   4. Copy the FULL key (39 chars starting with AIzaSy)")
        print("   5. Open .env file")
        print("   6. Replace entire line with:")
        print("      GEMINI_API_KEY=<paste_your_key_here>")
        print("   7. Save and run this test again")
        print("\n💡 TIP: Make sure you copy the key correctly!")
        print("   - No spaces before/after")
        print("   - Complete key (not truncated)")
        print("=" * 70)
