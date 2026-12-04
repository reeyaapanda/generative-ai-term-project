# Project 5: Offline Voice Conversion

**What it does:** You record yourself in the browser, and the app plays back **the same words, with your timing and intonation, in a different person's voice**. It runs entirely on the laptop, so Wi-Fi can be off.

## How it works (kNN-VC, "voice conversion by nearest neighbours")
1. **WavLM-Large** chops your speech into 20 ms pieces and describes each piece with 1,024 numbers that capture *what sound* it is.
2. We already have ~3 minutes of the **target voice**, chopped up the same way (7,706 pieces).
3. Each of *your* pieces is replaced by the average of the **k most similar target pieces**. The sound stays the same, but now it's in the target's voice.
4. **HiFi-GAN** (a vocoder) turns those numbers back into audio.

No training happens: it's a lookup over pretrained features.

**Fallback tab:** faster-whisper writes down your words, then Piper reads them aloud. It works, but it loses your rhythm and emotion.

## Pretrained models
| Role | Model | Source |
|---|---|---|
| Speech features | WavLM-Large (Microsoft) | `torch.hub` → [bshall/knn-vc](https://github.com/bshall/knn-vc) |
| Features → audio | HiFi-GAN, "prematched" checkpoint | same repo |
| Target voice | Piper `en_US-lessac-medium` reads 60 sentences | [rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices) |
| Fallback speech-to-text | faster-whisper `base.en` | [Systran/faster-whisper-base.en](https://huggingface.co/Systran/faster-whisper-base.en) |
| Fallback text-to-speech | Piper `en_US-lessac-medium` | same as above |

## How to run
```bash
conda activate genai
python ../setup_projects_2_and_5.py   # once, with internet: downloads every model
python build_target_voice.py          # once: Piper records the target voice (~5 s)
python app.py                         # opens http://127.0.0.1:7860. Turn Wi-Fi off and it still works.
```
Tested offline (all outside network calls blocked): 7.4 s of speech converts in ~1 s on a MacBook CPU, and Whisper transcribes the converted audio word-for-word the same as the original.

## Known limitation
The output can only sound like the target voice's 3 minutes of material. Sounds it never said (strong emotion, singing, laughing, a different accent) come out **muffled or robotic**, because there's no close neighbour to borrow. Also, the target is itself a synthetic voice (Piper), so the result sounds like a clear "audiobook narrator", not a real human friend. With a few minutes of a real person's recordings it would sound like them (with their consent).
