import sys
import os

# Ensure project root is in path
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.inference.detect_object import detect

if __name__ == "__main__":
    print("\n==============================")
    print("🔍 ONE-SHOT OBJECT DETECTION")
    print("📂 Using learned signatures")
    print("❌ No learning | ❌ No saving")
    print("==============================\n")

    detect()