"""
Quick Reset Script - Run this before each test session
Clears accumulated IDs from persistent gallery
"""
import os
from pathlib import Path

gallery_file = Path("persistent_gallery.pkl")

if gallery_file.exists():
    os.remove(gallery_file)
    print("✅ Persistent gallery cleared!")
    print("📝 All IDs will start fresh from #1")
else:
    print("ℹ️  No persistent gallery found (already clean)")

print("\n🚀 Now run: .\\run_streamlit.bat")
