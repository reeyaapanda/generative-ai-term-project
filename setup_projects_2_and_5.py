"""One-time setup for Projects 2 and 5: installs packages and downloads every pretrained model,
so both projects can later run with Wi-Fi OFF.

Run (takes ~10-15 min, ~3 GB download):
    conda activate genai
    python setup_projects_2_and_5.py

Safe to re-run: anything already downloaded is skipped.
"""
import os
import subprocess
import sys
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
P5_MODELS = os.path.join(ROOT, "project5_voice_conversion", "models")
PIPER_VOICE = "en_US-lessac-medium"   # the target voice (a clear US English reader)
PIPER_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/"


def step(msg):
    print(f"\n=== {msg} ===", flush=True)


def pip(*pkgs):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])


step("1/6 Installing Python packages")
pip("torch", "torchaudio", "gradio", "soundfile", "numpy", "faster-whisper", "piper-tts",  # project 5
    "pygame", "rembg", "onnxruntime", "pillow", "opencv-python-headless")                 # project 2

step("2/6 Project 2: background-removal model (rembg / U2-Net)")
from rembg import new_session  # noqa: E402
new_session("u2net")  # downloads ~170 MB to ~/.u2net the first time
print("u2net ready")

step("3/6 Project 5: kNN-VC voice conversion (WavLM-Large + HiFi-GAN) via torch.hub")
import torch  # noqa: E402
knn_vc = torch.hub.load("bshall/knn-vc", "knn_vc", prematched=True, trust_repo=True, pretrained=True, device="cpu")
print("kNN-VC ready, cached in", torch.hub.get_dir())

step("4/6 Project 5: Piper text-to-speech voice (used to build the target voice)")
os.makedirs(P5_MODELS, exist_ok=True)
for ext in (".onnx", ".onnx.json"):
    dst = os.path.join(P5_MODELS, PIPER_VOICE + ext)
    if not os.path.exists(dst):
        urllib.request.urlretrieve(PIPER_URL + PIPER_VOICE + ext, dst)
print("Piper voice ready:", PIPER_VOICE)

step("5/6 Project 5: faster-whisper speech-to-text model (fallback path)")
from faster_whisper import WhisperModel  # noqa: E402
WhisperModel("base.en", device="cpu", compute_type="int8", download_root=os.path.join(P5_MODELS, "whisper"))
print("faster-whisper base.en ready")

step("6/6 Checking everything loads")
import gradio, pygame, soundfile  # noqa: E401,E402,F401
print(f"torch {torch.__version__}, gradio {gradio.__version__}, pygame {pygame.version.ver}")
print("\nAll set! Projects 2 and 5 can now run offline.")
