# Project 2: Face Dodge (a game where I am the character)

**What it does:** Takes a normal photo of me, cuts out just my head with AI, and turns it into the player in a Pygame arcade game. Dodge the falling rocks (+10 each), catch the stars (+50). You have 3 lives, and it speeds up over time.

## Pretrained models (no training)
| Step | Model | Source |
|---|---|---|
| Find my face in the photo | RetinaFace detector from InsightFace `buffalo_l` | [deepinsight/insightface](https://github.com/deepinsight/insightface) (already downloaded in Project 1) |
| Remove the background | U²-Net via `rembg` | [danielgatis/rembg](https://github.com/danielgatis/rembg), [xuebinqin/U-2-Net](https://github.com/xuebinqin/U-2-Net) |
| Game engine | Pygame 2.6 (not AI) | pygame.org |

## How to run
```bash
conda activate genai
python make_sprite.py --photo ../project1_video_faceswap/IMG_0230.jpeg   # -> face.png (a few seconds)
python game.py
```
Controls: ←/→ (or A/D, or mouse). SPACE restarts after game over, ESC quits. Everything runs offline.

## Known limitation
The character is a **single still photo**: it can't blink, smile, or react, only flash red when hit. U²-Net also needs a clear photo. With busy backgrounds or hair blending into a dark background, bits of background stay or strands of hair get cut off. (A front-facing photo with even lighting works best.)
