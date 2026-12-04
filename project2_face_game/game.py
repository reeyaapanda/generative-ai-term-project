"""Step 2: Face Dodge, a Pygame arcade game where the player is MY face.

    python make_sprite.py   # once: creates face.png from my photo
    python game.py

Controls: Left/Right arrows (or A/D, or move the mouse). Dodge the falling rocks, catch the stars.
3 lives; it gets faster over time. SPACE to restart, ESC to quit.
"""
import math
import os
import random
import sys

import pygame

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 800, 600
FACE = 110


def main(auto_frames=0, shot=None):
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Face Dodge")
    clock = pygame.time.Clock()
    font, big = pygame.font.SysFont("arial", 28, bold=True), pygame.font.SysFont("arial", 64, bold=True)

    face_path = os.path.join(HERE, "face.png")
    if not os.path.exists(face_path):
        sys.exit("face.png not found. Run:  python make_sprite.py")
    face = pygame.transform.smoothscale(pygame.image.load(face_path).convert_alpha(), (FACE, FACE))
    hurt = face.copy(); hurt.fill((255, 60, 60, 255), special_flags=pygame.BLEND_RGBA_MULT)
    stars_bg = [(random.randrange(W), random.randrange(H), random.random()) for _ in range(80)]

    def reset():
        return dict(x=W / 2, things=[], score=0, lives=3, t=0, hit=0, over=False)
    s = reset()

    frame = 0
    while True:
        dt = clock.tick(60) / 1000
        frame += 1
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit(); return
            if e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE and s["over"]:
                s = reset()
            if e.type == pygame.MOUSEMOTION:
                s["x"] = e.pos[0]

        if not s["over"]:
            s["t"] += dt
            speed = 1 + s["t"] / 20                        # slowly gets harder
            keys = pygame.key.get_pressed()
            move = (keys[pygame.K_RIGHT] or keys[pygame.K_d]) - (keys[pygame.K_LEFT] or keys[pygame.K_a])
            if auto_frames:                                # demo bot for the automated test
                move = math.sin(frame / 25)
            s["x"] = max(FACE / 2, min(W - FACE / 2, s["x"] + move * 450 * dt))

            if random.random() < 0.035 * speed:            # spawn rocks (bad) and stars (good)
                kind = "star" if random.random() < 0.2 else "rock"
                s["things"].append(dict(kind=kind, x=random.uniform(20, W - 20), y=-30,
                                        r=random.randint(14, 30) if kind == "rock" else 16,
                                        v=random.uniform(180, 300) * speed, spin=random.random() * 6))
            fx, fy = s["x"], H - FACE / 2 - 10
            for th in s["things"][:]:
                th["y"] += th["v"] * dt; th["spin"] += dt * 3
                if math.hypot(th["x"] - fx, th["y"] - fy) < th["r"] + FACE * 0.42:
                    s["things"].remove(th)
                    if th["kind"] == "star":
                        s["score"] += 50
                    elif s["hit"] <= 0:
                        s["lives"] -= 1; s["hit"] = 1.0
                        s["over"] = s["lives"] <= 0
                elif th["y"] > H + 40:
                    s["things"].remove(th)
                    if th["kind"] == "rock":
                        s["score"] += 10                   # points for every rock dodged
            s["hit"] -= dt

        # ---- draw ----
        screen.fill((18, 22, 48))
        for i, (sx, sy, b) in enumerate(stars_bg):
            yy = (sy + frame * (0.3 + b)) % H
            pygame.draw.circle(screen, (int(90 + 120 * b),) * 3, (sx, int(yy)), 1 + int(b * 1.5))
        for th in s["things"]:
            if th["kind"] == "rock":
                pts = [(th["x"] + th["r"] * (0.8 + 0.2 * math.sin(k * 2.3)) * math.cos(th["spin"] + k * 1.05),
                        th["y"] + th["r"] * (0.8 + 0.2 * math.sin(k * 2.3)) * math.sin(th["spin"] + k * 1.05)) for k in range(6)]
                pygame.draw.polygon(screen, (130, 110, 100), pts); pygame.draw.polygon(screen, (70, 60, 55), pts, 3)
            else:
                pts = [(th["x"] + (16 if k % 2 == 0 else 7) * math.cos(th["spin"] + k * math.pi / 5),
                        th["y"] + (16 if k % 2 == 0 else 7) * math.sin(th["spin"] + k * math.pi / 5)) for k in range(10)]
                pygame.draw.polygon(screen, (255, 215, 70), pts)
        img = hurt if s["hit"] > 0 and int(s["hit"] * 10) % 2 == 0 else face
        bob = 4 * math.sin(frame / 8)
        screen.blit(img, img.get_rect(center=(s["x"], H - FACE / 2 - 10 + bob)))

        screen.blit(font.render(f"Score {s['score']}", True, (255, 255, 255)), (16, 12))
        screen.blit(font.render("♥ " * s["lives"], True, (255, 90, 110)), (W - 130, 12))
        if s["over"]:
            for txt, f, y in [("GAME OVER", big, H / 2 - 50), (f"Score {s['score']}  -  SPACE to play again", font, H / 2 + 20)]:
                r = f.render(txt, True, (255, 255, 255)); screen.blit(r, r.get_rect(center=(W / 2, y)))
        pygame.display.flip()

        if auto_frames and frame >= auto_frames:          # automated test: save a screenshot and exit
            pygame.image.save(screen, shot); pygame.quit()
            print(f"ran {frame} frames, score {s['score']}, lives {s['lives']}"); return


if __name__ == "__main__":
    main()
