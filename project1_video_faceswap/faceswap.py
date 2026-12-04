"""Project 1, part B: put my face into the generated video. Runs locally on the laptop (CPU).

Usage:
    python faceswap.py --video generated.mp4 --selfie IMG_0230.jpeg IMG_3435.jpeg IMG_5698.jpeg

With several photos, their identity embeddings are averaged (a steadier "you" signal than one photo).

Pretrained models (downloaded automatically the first time, into ./models):
  - buffalo_l (InsightFace): face detector (RetinaFace) + identity recognizer (ArcFace)
  - inswapper_128.onnx (InsightFace): redraws a face with a new identity
"""
import argparse
import os

import cv2
import imageio
import numpy as np

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


def load_models():
    import insightface
    from insightface.app import FaceAnalysis

    providers = ["CPUExecutionProvider"]
    # buffalo_l: finds faces, 5 landmarks (eyes, nose, mouth corners), and a 512-number identity embedding
    app = FaceAnalysis(name="buffalo_l", root=MODEL_DIR, providers=providers)
    app.prepare(ctx_id=-1, det_size=(640, 640))

    swapper_path = os.path.join(MODEL_DIR, "inswapper_128.onnx")
    if not os.path.exists(swapper_path):
        from huggingface_hub import hf_hub_download
        # Public mirror of InsightFace's inswapper_128 (the original download link was retired).
        hf_hub_download("ezioruan/inswapper_128.onnx", "inswapper_128.onnx", local_dir=MODEL_DIR)
    swapper = insightface.model_zoo.get_model(swapper_path, providers=providers)
    return app, swapper


def biggest_face(faces):
    return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", default="generated.mp4", help="video from the Colab notebook")
    ap.add_argument("--selfie", required=True, nargs="+", help="one or more photos of you (front-facing works best)")
    ap.add_argument("--out", default="outputs", help="folder for the results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    print("1) Loading pretrained face models...")
    app, swapper = load_models()

    print("2) Reading my identity from the photo(s)...")
    mine = []
    for path in args.selfie:
        img = cv2.imread(path)
        assert img is not None, f"Could not read {path}"
        faces = app.get(img)
        assert faces, f"No face found in {path}. Use a brighter, front-facing photo."
        mine.append(biggest_face(faces))
        print(f"   {path}: found {len(faces)} face(s)")
    me = mine[0]  # the first photo's face object, carrying the averaged identity
    if len(mine) > 1:
        avg = np.mean([f.normed_embedding for f in mine], axis=0)
        me["embedding"] = avg / np.linalg.norm(avg) * np.linalg.norm(me.embedding)
    print(f"   identity = {me.normed_embedding.shape[0]} numbers (averaged over {len(mine)} photo(s))")

    print("3) Swapping the face in every frame...")
    reader = imageio.get_reader(args.video)
    fps = reader.get_meta_data().get("fps", 8)
    swapped, side_by_side, misses, n = [], [], 0, 0
    for n, frame_rgb in enumerate(reader, start=1):
        frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        result = frame.copy()
        targets = app.get(frame)
        if not targets:
            misses += 1  # no face in this frame -> keep it unchanged
        for t in targets:
            result = swapper.get(result, t, me, paste_back=True)
        out_rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
        swapped.append(out_rgb)
        side_by_side.append(np.hstack([frame_rgb, out_rgb]))

    imageio.mimsave(os.path.join(args.out, "faceswap.mp4"), swapped, fps=fps, quality=8, macro_block_size=1)
    imageio.mimsave(os.path.join(args.out, "before_after.mp4"), side_by_side, fps=fps, quality=8, macro_block_size=1)
    print(f"Done: {n} frames, no face found in {misses}. Results in {args.out}/faceswap.mp4 and before_after.mp4")


if __name__ == "__main__":
    main()
