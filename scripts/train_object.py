import argparse
import sys
import subprocess

def run_step(description, command):
    print(f"\n🔹 {description}")
    print(f"➡ Running: {' '.join(command)}")

    result = subprocess.run(command)
    if result.returncode != 0:
        print(f"\n❌ FAILED at step: {description}")
        sys.exit(1)

    print(f"✅ Completed: {description}")

def main(object_name):
    python = sys.executable  # 👈 THIS IS THE FIX

    run_step(
        "Live image capture",
        [python, "src/capture/capture_angles.py", "--object", object_name]
    )

    run_step(
        "Background removal",
        [python, "src/preprocessing/remove_background.py", "--object", object_name]
    )

    run_step(
        "Object segmentation",
        [python, "src/preprocessing/segment_object.py", "--object", object_name]
    )

    run_step(
        "Shape feature extraction",
        [python, "src/feature_extraction/shape_features.py", "--object", object_name]
    )

    run_step(
        "Color feature extraction",
        [python, "src/feature_extraction/color_features.py", "--object", object_name]
    )

    run_step(
        "Texture feature extraction",
        [python, "src/feature_extraction/texture_features.py", "--object", object_name]
    )

    run_step(
        "Semantic feature extraction",
        [python, "src/feature_extraction/semantic_features.py", "--object", object_name]
    )

    run_step(
        "Building object signature",
        [python, "src/fusion/build_signature.py", "--object", object_name]
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--object", required=True)
    args = parser.parse_args()
    main(args.object)