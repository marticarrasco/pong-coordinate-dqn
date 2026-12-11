"""Shared animated display for human play, scripted watch mode and GIF export."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
from pathlib import Path

from matplotlib import get_data_path
from PIL import Image, ImageDraw, ImageFont

from .env import HALF, Pong, screen_positions
from .evaluation import Policy

WIDTH, HEIGHT = 760, 488
COURT = (32, 99, 728, 409)
BG, INK, MUTED = "#101d27", "#f0eee3", "#a9b8ba"
BLUE, GOLD = "#75c7e4", "#eac37d"


@lru_cache(maxsize=12)
def font(size: int, bold: bool = False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(get_data_path()) / "fonts" / "ttf" / name), size)


class Match:
    def __init__(self, policy: Policy, mode: str, seed: int):
        if mode not in ("play", "watch"):
            raise ValueError("mode must be play or watch")
        self.env = Pong(seed)
        self.obs = self.env.reset()
        self.policy = policy
        self.mode = mode
        self.score = Counter()
        self.hold = 0
        self.paused = False
        self.message = ""

    def tick(self, right_action: int = 1) -> None:
        if self.paused:
            return
        if self.hold:
            self.hold -= 1
            if self.hold == 0:
                self.obs = self.env.reset()
                self.message = ""
            return
        t = self.env.step(self.policy(self.obs), right_action if self.mode == "play" else None)
        self.obs = t.obs
        if self.env.done:
            self.score[t.reward] += 1
            self.message = {1: "DQN scores", -1: "Right paddle scores", 0: "Point timed out"}[t.reward]
            self.hold = 18


def frame(match: Match, name: str) -> Image.Image:
    image = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(image)
    draw.text((32, 17), "COORDINATE PONG", font=font(14, True), fill=INK)
    draw.text((728, 17), name, font=font(13), fill=MUTED, anchor="ra")
    draw.text((32, 60), "DQN", font=font(18, True), fill=BLUE)
    right = "Human" if match.mode == "play" else "Scripted tracker"
    draw.text((728, 60), right, font=font(18, True), fill=GOLD, anchor="ra")
    draw.text((380, 63), f"{match.score[1]}   :   {match.score[-1]}", font=font(28, True),
              fill=INK, anchor="mm")
    x0, y0, x1, y1 = COURT
    w, h = x1 - x0, y1 - y0
    draw.rectangle(COURT, fill="#192d39", outline="#526672")
    for y in range(y0 + 5, y1 - 4, 17):
        draw.line((WIDTH / 2, y, WIDTH / 2, y + 7), fill="#526672", width=2)
    x, y, left, rival = screen_positions(match.obs, w, h)
    for px, py, color in [(x0, left, BLUE), (x1, rival, GOLD)]:
        draw.rounded_rectangle((px - 4, y0 + py - HALF * h, px + 4, y0 + py + HALF * h),
                               radius=3, fill=color)
    draw.ellipse((x0 + x - 5, y0 + y - 5, x0 + x + 5, y0 + y + 5), fill=INK)
    message = "Paused" if match.paused else match.message
    if message:
        draw.rounded_rectangle((264, 228, 496, 276), radius=6, fill=BG)
        draw.text((380, 252), message, font=font(17, True), fill=INK, anchor="mm")
    detail = f"Point {sum(match.score.values()) + int(not match.hold)}   /   Tick {match.env.steps}"
    draw.text((32, 427), detail, font=font(14), fill=INK)
    draw.text((728, 427), f"Timeouts  {match.score[0]}", font=font(14), fill=MUTED, anchor="ra")
    controls = "↑ ↓ or W S   Move right paddle     ·     " if match.mode == "play" else ""
    draw.text((32, 454), controls + "Space   Pause     ·     Esc   Close", font=font(13), fill=MUTED)
    return image


def export_gif(match: Match, name: str, path: Path, frames: int) -> None:
    if match.mode != "watch" or frames < 1:
        raise ValueError("GIF export requires watch mode and a positive frame count")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Stream frames into Pillow to avoid keeping a list of RGB images.
    def images():
        for _ in range(frames - 1):
            match.tick()
            yield frame(match, name).convert("P", palette=Image.Palette.ADAPTIVE, colors=64)
    first = frame(match, name).convert("P", palette=Image.Palette.ADAPTIVE, colors=64)
    first.save(path, format="GIF", save_all=True, append_images=images(), duration=40,
               loop=0, optimize=True, disposal=1)


class Window:
    def __init__(self, root, match: Match, name: str):
        import tkinter as tk
        self.root, self.match, self.name = root, match, name
        self.keys: set[str] = set()
        root.title("Coordinate Pong")
        root.resizable(False, False)
        self.label = tk.Label(root, borderwidth=0, highlightthickness=0)
        self.label.pack()
        root.bind("<KeyPress>", self.press)
        root.bind("<KeyRelease>", self.release)
        root.bind("<FocusOut>", lambda _: self.keys.clear())
        self.refresh()

    def press(self, event) -> None:
        key = event.keysym.lower()
        if key == "escape":
            self.root.destroy()
        elif key == "space" and key not in self.keys:
            self.match.paused = not self.match.paused
        self.keys.add(key)

    def release(self, event) -> None:
        self.keys.discard(event.keysym.lower())

    def refresh(self) -> None:
        from PIL import ImageTk
        up = bool(self.keys.intersection({"w", "up"}))
        down = bool(self.keys.intersection({"s", "down"}))
        self.match.tick(1 + int(down) - int(up))
        self.photo = ImageTk.PhotoImage(frame(self.match, self.name))
        self.label.configure(image=self.photo)
        self.root.after(40, self.refresh)


def demo(path: Path, mode: str, seed: int, gif: Path | None, frames: int) -> None:
    import torch
    from .dqn import greedy, load_policy
    torch.set_num_threads(1)
    match = Match(greedy(load_policy(path)), mode, seed)
    if gif is not None:
        export_gif(match, path.parent.name, gif, frames)
    else:
        import tkinter as tk
        root = tk.Tk()
        Window(root, match, path.parent.name)
        root.mainloop()
