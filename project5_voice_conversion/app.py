"""Project 5: offline voice conversion. Record your voice -> hear the same words in another voice.

Run (Wi-Fi can be OFF):
    python build_target_voice.py     # once: creates the target voice recordings
    python app.py                    # opens http://127.0.0.1:7860

Tab 1 (main): kNN-VC, real voice conversion (keeps your timing and intonation, swaps the voice).
Tab 2 (fallback): faster-whisper writes down your words, then Piper reads them in its voice.
"""
import glob
import os
import time
import wave

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"  # no usage pings
os.environ["HF_HUB_OFFLINE"] = "1"                # never try to download anything

import gradio as gr
import numpy as np
import soundfile as sf
import torch
import torchaudio

HERE = os.path.dirname(os.path.abspath(__file__))
KNN_CODE = os.path.expanduser("~/.cache/torch/hub/bshall_knn-vc_master")  # downloaded by setup script
TARGET_DIR = os.path.join(HERE, "target_voice")
PIPER_VOICE = os.path.join(HERE, "models", "en_US-lessac-medium.onnx")
WHISPER_DIR = os.path.join(HERE, "models", "whisper", "models--Systran--faster-whisper-base.en", "snapshots")
OUT_DIR = os.path.join(HERE, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)


def _load_audio(path, normalize=True, **_):
    """torchaudio.load replacement (new torchaudio needs an extra package, torchcodec).
    Reads any wav, mixes stereo down to mono."""
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    return torch.from_numpy(x.mean(axis=1, keepdims=True).T.copy()), sr


torchaudio.load = _load_audio

# ---------- load the pretrained models once at startup ----------
print("Loading kNN-VC (WavLM-Large encoder + HiFi-GAN vocoder)...")
knn_vc = torch.hub.load(KNN_CODE, "knn_vc", source="local", prematched=True, pretrained=True, device="cpu")
targets = sorted(glob.glob(os.path.join(TARGET_DIR, "*.wav")))
assert targets, "No target voice yet. Run:  python build_target_voice.py"
cache = os.path.join(TARGET_DIR, "matching_set.pt")
if os.path.exists(cache):
    matching_set = torch.load(cache)
else:
    print(f"Turning {len(targets)} target clips into WavLM features (once)...")
    matching_set = knn_vc.get_matching_set(targets)
    torch.save(matching_set, cache)
print(f"Target voice: {matching_set.shape[0]} sound snippets (20 ms each)")

print("Loading faster-whisper base.en and Piper...")
from faster_whisper import WhisperModel  # noqa: E402
from piper_tts import PiperVoice  # noqa: E402

whisper = WhisperModel(os.path.join(WHISPER_DIR, os.listdir(WHISPER_DIR)[0]), device="cpu", compute_type="int8")
piper = PiperVoice.load(PIPER_VOICE)
print("Ready.")


# ---------- the two pipelines ----------
def convert_knn(mic_path, topk):
    if not mic_path:
        raise gr.Error("Record something first.")
    t0 = time.time()
    query = knn_vc.get_features(mic_path)                    # my speech -> WavLM features
    out = knn_vc.match(query, matching_set, topk=int(topk))  # swap each 20 ms for nearest target snippets, vocode
    path = os.path.join(OUT_DIR, "converted_knn.wav")
    sf.write(path, out.numpy(), 16000)
    secs = query.shape[0] * 0.02
    return path, f"Converted {secs:.1f} s of speech in {time.time() - t0:.1f} s (k = {int(topk)})"


def convert_fallback(mic_path):
    if not mic_path:
        raise gr.Error("Record something first.")
    t0 = time.time()
    segments, _ = whisper.transcribe(mic_path)
    text = " ".join(s.text.strip() for s in segments).strip()
    if not text:
        raise gr.Error("Didn't catch any words. Try again, a bit louder.")
    path = os.path.join(OUT_DIR, "converted_tts.wav")
    with wave.open(path, "wb") as wf:
        piper.synthesize_wav(text, wf)
    return text, path, f"Done in {time.time() - t0:.1f} s"


# ---------- the web page (served only on this computer) ----------
with gr.Blocks(title="Offline Voice Conversion") as demo:
    gr.Markdown("# 🎙️ Offline Voice Conversion\nRecord yourself, then hear the same words in a different voice. "
                "Everything runs on this laptop with no internet.")
    with gr.Tab("1 · kNN-VC (voice conversion)"):
        gr.Markdown("Keeps **your timing and intonation**; only the voice changes.")
        mic1 = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Your voice")
        k = gr.Slider(1, 8, value=4, step=1, label="k: how many target snippets to average (higher = smoother)")
        btn1 = gr.Button("Convert", variant="primary")
        out1 = gr.Audio(label="Converted voice", autoplay=True)
        info1 = gr.Markdown()
        btn1.click(convert_knn, [mic1, k], [out1, info1])
    with gr.Tab("2 · Fallback: speech-to-text → text-to-speech"):
        gr.Markdown("Whisper writes down your words, and Piper reads them aloud. "
                    "This loses your rhythm and emotion, which is why it's only the fallback.")
        mic2 = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Your voice")
        btn2 = gr.Button("Convert", variant="primary")
        text2 = gr.Textbox(label="What Whisper heard")
        out2 = gr.Audio(label="Piper voice", autoplay=True)
        info2 = gr.Markdown()
        btn2.click(convert_fallback, [mic2], [text2, out2, info2])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", inbrowser=True)
