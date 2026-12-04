"""Step 1: turn a photo of me into a game character (a transparent PNG of my head).

    python make_sprite.py --photo ../project1_video_faceswap/IMG_0230.jpeg

Pretrained models (no training):
  - InsightFace buffalo_l (RetinaFace detector), already downloaded in Project 1: finds where my face is
  - rembg U^2-Net: removes the background around my head (person vs background mask)
"""
import argparse
import os

import cv2
import numpy as np
from PIL import Image
from rembg import new_session, remove

HERE = os.path.dirname(os.path.abspath(__file__))
P1_MODELS = os.path.join(HERE, "..", "project1_video_faceswap", "models")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photo", default=os.path.join(HERE, "..", "project1_video_faceswap", "IMG_0230.jpeg"))
    ap.add_argument("--out", default=os.path.join(HERE, "face.png"))
    args = ap.parse_args()

    img = cv2.imread(args.photo)
    assert img is not None, f"Could not read {args.photo}"

    # 1) Find the face box (largest face in the photo)
    from insightface.app import FaceAnalysis
    det = FaceAnalysis(name="buffalo_l", root=P1_MODELS, allowed_modules=["detection"], providers=["CPUExecutionProvider"])
    det.prepare(ctx_id=-1, det_size=(640, 640))
    faces = det.get(img)
    assert faces, "No face found. Use a brighter, front-facing photo."
    x1, y1, x2, y2 = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])).bbox

    # 2) Crop a bit wider than the face so hair and chin are included
    w, h = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2 - 0.1 * h
    half = 0.85 * max(w, h)
    H, W = img.shape[:2]
    l, t = int(max(cx - half, 0)), int(max(cy - half, 0))
    r, b = int(min(cx + half, W)), int(min(cy + half, H))
    crop = Image.fromarray(cv2.cvtColor(img[t:b, l:r], cv2.COLOR_BGR2RGB))

    # 3) Remove the background with U^2-Net
    cut = remove(crop, session=new_session("u2net"))   # RGBA, background alpha = 0

    # 4) Soft circular fade so the edges of shoulders/neck look clean
    a = np.array(cut)
    yy, xx = np.mgrid[:a.shape[0], :a.shape[1]]
    rr = np.hypot((xx - a.shape[1] / 2) / (a.shape[1] / 2), (yy - a.shape[0] / 2) / (a.shape[0] / 2))
    a[..., 3] = (a[..., 3] * np.clip((1.0 - rr) / 0.12, 0, 1)).astype(np.uint8)
    Image.fromarray(a).resize((256, 256), Image.LANCZOS).save(args.out)
    print(f"Saved my game character to {args.out}")


if __name__ == "__main__":
    main()
