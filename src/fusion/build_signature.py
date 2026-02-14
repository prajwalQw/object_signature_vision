import os
import json
import argparse
import numpy as np

def load_feature(path, name):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{name} not found at {path}")
    return np.load(path)

def build_signature(object_name):
    feature_dir = os.path.join("features", object_name)
    signature_dir = "signatures"
    os.makedirs(signature_dir, exist_ok=True)

    shape = load_feature(os.path.join(feature_dir, "shape.npy"), "Shape features")
    color = load_feature(os.path.join(feature_dir, "color.npy"), "Color features")
    texture = load_feature(os.path.join(feature_dir, "texture.npy"), "Texture features")
    semantic = load_feature(os.path.join(feature_dir, "semantic.npy"), "Semantic features")

    signature = {
        "object_name": object_name,
        "shape": {
            "mean": shape.mean(axis=0).tolist(),
            "variance": shape.var(axis=0).tolist(),
            "dim": shape.shape[1]
        },
        "color": {
            "mean": color.mean(axis=0).tolist(),
            "variance": color.var(axis=0).tolist(),
            "dim": color.shape[1]
        },
        "texture": {
            "mean": texture.mean(axis=0).tolist(),
            "variance": texture.var(axis=0).tolist(),
            "dim": texture.shape[1]
        },
        "semantic": {
            "mean": semantic.mean(axis=0).tolist(),
            "variance": semantic.var(axis=0).tolist(),
            "dim": semantic.shape[1]
        }
    }

    out_path = os.path.join(signature_dir, f"{object_name}_signature.json")
    with open(out_path, "w") as f:
        json.dump(signature, f, indent=4)

    print(f"🧠 Object signature created: {out_path}")

    print("📊 Signature summary:")
    print(f"  Shape dim     : {signature['shape']['dim']}")
    print(f"  Color dim     : {signature['color']['dim']}")
    print(f"  Texture dim   : {signature['texture']['dim']}")
    print(f"  Semantic dim  : {signature['semantic']['dim']}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build object signature from features")
    parser.add_argument("--object", required=True, help="Object name (e.g., apple)")
    args = parser.parse_args()

    build_signature(args.object)