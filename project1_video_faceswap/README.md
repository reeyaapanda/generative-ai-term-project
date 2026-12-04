# Project 1: Text-to-Video + Face Swap

**What it does:** a pretrained video diffusion model turns a text prompt into a ~6 s video of a person (part A, on Google Colab's free GPU). Then a pretrained face model replaces that person's face in every frame with my face from a selfie (part B, **locally on my laptop**).

Why two parts: Colab's free tier doesn't allow face-swap tools, so the face swap runs on my Mac instead (it only needs a CPU and takes about a minute).

## Pretrained models (nothing trained)
| Part | Model | Source | What it does |
|---|---|---|---|
| A | T5-XXL text encoder (bundled with CogVideoX) | [THUDM/CogVideoX-2b](https://huggingface.co/THUDM/CogVideoX-2b) | Turns the prompt into embeddings |
| A | **CogVideoX-2B** (3D transformer + 3D VAE, Apache-2.0), via 🤗 `diffusers` | [THUDM/CogVideoX-2b](https://huggingface.co/THUDM/CogVideoX-2b) | Denoises random noise into 49 frames, 720×480, 8 fps |
| B | **InsightFace buffalo_l** (RetinaFace detector + ArcFace recognizer) | [deepinsight/insightface releases](https://github.com/deepinsight/insightface/releases) | Finds faces, 5 landmarks, 512-number identity embedding |
| B | **inswapper_128.onnx** (InsightFace) | public mirror: [ezioruan/inswapper_128.onnx](https://huggingface.co/ezioruan/inswapper_128.onnx) | Redraws each face with my identity, keeps pose/expression/light |

## How to run
**Part A: video (Colab, ~15–20 min)**
1. Upload `project1_text_to_video_colab.ipynb` to [Colab](https://colab.research.google.com), set *Runtime → Change runtime type → T4 GPU*.
2. *Run all*. Download `generated.mp4` into this folder.

**Part B: face swap (laptop, ~1 min)**
```bash
conda activate genai
pip install insightface onnxruntime opencv-python-headless imageio imageio-ffmpeg huggingface_hub
python faceswap.py --video generated.mp4 --selfie IMG_0230.jpeg IMG_3435.jpeg IMG_5698.jpeg
```
With several photos, their identity embeddings are averaged. Results: `outputs/faceswap.mp4` and `outputs/before_after.mp4`. Models download to `models/` the first time (~830 MB).

## Known limitation
**The computer thinks it's me, people don't.** Measured with the ArcFace recognizer (cosine similarity to my photos): original AI woman 0.07, swap with 1 photo 0.85, swap with 3 photos averaged 0.94, while my own three real photos only score 0.68–0.72 against each other. inswapper is trained to match this exact embedding, so the score is inflated, but humans also judge face shape, jaw, expression and skin tone, which the swapper keeps from the generated person. A second or third swap pass didn't raise the score, it only added blur.

inswapper works on a **128×128 face crop**, so the swapped face is softer than the rest of the frame. The swap is skipped on frames where the generated face is small, turned sideways, or blocked. CogVideoX-2B is also limited to short, low-resolution clips (6 s, 720×480).

Responsible use: I only swap in my own face. The outputs are synthetic.
